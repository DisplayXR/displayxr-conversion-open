; DisplayXR open-model conversion provider installer
; Copyright 2026, The DisplayXR Project
; SPDX-License-Identifier: BSL-1.0
;
; Installs DisplayXR-OpenConversion.dll (+ ONNX Runtime and DirectML, shipped next to it) and
; the default model-pack manifest, and writes the provider registry row under
; HKLM\Software\DisplayXR\ConversionProviders\open-conversion (runtime spec
; conversion-provider-discovery.md sections 3.1 and 3.8). It never downloads a model: the pack
; lists blobs by URL and SHA-256, and the runtime model store fetches them on first use.
;
; Order-independent: no runtime prerequisite. The uninstaller removes only this provider row
; and files, never the runtime or its model store.
;
; Build-time definitions: VERSION, DIST_DIR (a `cmake --install` tree), OUTPUT_DIR,
; ALLOWLIST_NSH (see below), and SIGN_CMD (optional; see "Code signing").
;
; ADR-054 N4b: the runtime's provenance gate ENFORCES on Windows — a component DLL must be
; Authenticode-signed or have its SHA-256 under HKLM\Software\DisplayXR\Trust\Allowlist, or
; the loader refuses it as `unverified`. These builds are unsigned, so the installer writes
; the digest of exactly the DLL it ships (generated at packaging time by
; installer/gen_allowlist_nsh.cmake into ALLOWLIST_NSH) and the uninstaller removes the
; same row. Without it the 0.1.0 release installed a provider the runtime never loaded.

!ifndef VERSION
	!define VERSION "0.0.0"
!endif
!ifndef DIST_DIR
	!error "pass -DDIST_DIR=<cmake install tree>"
!endif
!ifndef OUTPUT_DIR
	!define OUTPUT_DIR "."
!endif

; Code signing (SIGN_CMD; undefined or empty = unsigned build, exactly as before). No
; certificate or secret lives here: the signing provider passes a per-file signer command
; that takes the file path as its last argument. The installer .exe is signed via
; !finalize; the UNINSTALLER via a two-pass build (compile an INNER installer whose only
; job is to emit the uninstaller to %TEMP%, run it, sign that file, File-include it in the
; real pass), because !uninstfinalize can leave the uninstaller with the installer's
; certificate-table pointer dangling past its end. Same recipe as the DisplayXR runtime and
; the Leia conversion provider. The provider DLL itself is signed BEFORE makensis runs, by
; the caller, and the allowlist row (ALLOWLIST_NSH) is generated from the signed bytes.
!ifndef INNER
	!ifdef SIGN_CMD
		!if "${SIGN_CMD}" != ""
			!ifdef ALLOWLIST_NSH
				!define OC_INNER_ALLOWLIST '"-DALLOWLIST_NSH=${ALLOWLIST_NSH}"'
			!else
				!define OC_INNER_ALLOWLIST ''
			!endif
			!finalize '${SIGN_CMD} "%1"'
			!makensis '-DINNER "-DVERSION=${VERSION}" "-DDIST_DIR=${DIST_DIR}" ${OC_INNER_ALLOWLIST} "DisplayXROpenConversionInstaller.nsi"' = 0
			; makensis runs in the script's own directory (its default, i.e. no /NOCD), so the inner
			; pass names the script by file. Its .onInit writes %TEMP%\OpenConversion_Uninstall.exe,
			; then Quit (exit 2).
			!system '"$%TEMP%\DisplayXROpenConversion_inner.exe"' = 2
			!system '${SIGN_CMD} "$%TEMP%\OpenConversion_Uninstall.exe"' = 0
			!define USE_PRESIGNED_UNINST
		!endif
	!endif
!endif

!ifdef ALLOWLIST_NSH
	!include "${ALLOWLIST_NSH}"
!else
	!warning "ALLOWLIST_NSH not defined: this installer will write no provenance allowlist row, and an enforcing runtime will refuse the unsigned provider DLL"
	!macro DXR_ALLOWLIST_WRITE
	!macroend
	!macro DXR_ALLOWLIST_REMOVE
	!macroend
!endif

!define PROVIDER_ID "open-conversion"
!define ROW "Software\DisplayXR\ConversionProviders\${PROVIDER_ID}"
!define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\DisplayXROpenConversion"

Name "DisplayXR Open Conversion ${VERSION}"
; Icon paths are relative to this script: makensis runs from its directory (as the
; relative !include and the INNER pass rely on). ${__FILEDIR__} doubles the directory
; when the script is named by a relative path.
Icon "assets\conversion\displayxr-conversion.ico"
UninstallIcon "assets\conversion\displayxr-conversion_uninstall.ico"
!ifdef INNER
	OutFile "$%TEMP%\DisplayXROpenConversion_inner.exe"
	RequestExecutionLevel user
!else
	OutFile "${OUTPUT_DIR}\DisplayXROpenConversionSetup-${VERSION}.exe"
	RequestExecutionLevel admin
!endif
InstallDir "$PROGRAMFILES64\DisplayXR\Plugins\OpenConversion"
InstallDirRegKey HKLM "Software\DisplayXR\Plugins\OpenConversion" "InstallPath"
ShowInstDetails show
ShowUninstDetails show
; A locked file aborts the install (non-zero exit) instead of being skipped under a new
; registry Version.
AllowSkipFiles off

!include "x64.nsh"
!include "LogicLib.nsh"
!include "OcRestartManager.nsh"

Var MaintMutex

!insertmacro OC_RM_FUNCTIONS ""
!insertmacro OC_RM_FUNCTIONS "un."

Function .onInit
!ifdef INNER
	; Inner signing pass only: emit the uninstaller (the binary the outer pass signs and
	; File-includes), then bail: no UI, no install, no registry. Exits 2 by design.
	SetSilent silent
	WriteUninstaller "$%TEMP%\OpenConversion_Uninstall.exe"
	Quit
!endif
	${IfNot} ${RunningX64}
		SetErrorLevel 3
		Abort
	${EndIf}
	SetRegView 64
	; Hold the provider maintenance mutex for the whole install, so the service does not
	; respawn the conversion host into a half-written install (spec 3.8 steps 1 and 6).
	System::Call 'kernel32::CreateMutexW(p 0, i 1, w "Global\DisplayXR-ConvMaintenance-${PROVIDER_ID}") p .r0'
	StrCpy $MaintMutex $0
FunctionEnd

Function .onInstSuccess
	${If} $MaintMutex != 0
		System::Call 'kernel32::CloseHandle(p $MaintMutex)'
	${EndIf}
FunctionEnd

Function .onInstFailed
	Call OcRmEnd
	${If} $MaintMutex != 0
		System::Call 'kernel32::CloseHandle(p $MaintMutex)'
	${EndIf}
FunctionEnd

Page directory
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Section "Open Conversion provider"
	SectionIn RO
	SetRegView 64
	; Spec 3.8 steps 2-3: close the conversion host that still maps the provider (an upgrade
	; with the service running), so the File below does not hit a locked DLL.
	Call OcRmCloseHost
	SetOutPath "$INSTDIR"
	File /r "${DIST_DIR}\*.*"
	; Apps & Features icon: the provider DLL carries no icon resource.
	File "/oname=displayxr-conversion.ico" "assets\conversion\displayxr-conversion.ico"
!ifdef USE_PRESIGNED_UNINST
	File "/oname=Uninstall.exe" "$%TEMP%\OpenConversion_Uninstall.exe"
!else
	WriteUninstaller "$INSTDIR\Uninstall.exe"
!endif

	; The row. Values first, Version LAST (the "row complete" marker).
	WriteRegStr   HKLM "${ROW}" "Binary"          "$INSTDIR\DisplayXR-OpenConversion.dll"
	WriteRegStr   HKLM "${ROW}" "DisplayName"     "DisplayXR Open Conversion"
	WriteRegStr   HKLM "${ROW}" "Vendor"          "DisplayXR"
	WriteRegStr   HKLM "${ROW}" "UninstallString" "$\"$INSTDIR\Uninstall.exe$\""
	WriteRegDWORD HKLM "${ROW}" "ProbeOrder"      200
	; Packs is a REG_MULTI_SZ (NSIS has no native writer): the default pack, plus the
	; research-only splat pack when this build ships it (a manifest only: its weights are
	; never shipped, the user builds them locally and the model store holds them).
	StrCpy $1 "$INSTDIR\dxr-open-default.models.json"
	${If} ${FileExists} "$INSTDIR\dxr-open-sharp.models.json"
		StrCpy $1 "$1\0$INSTDIR\dxr-open-sharp.models.json"
	${EndIf}
	nsExec::ExecToLog '"$SYSDIR\reg.exe" add "HKLM\${ROW}" /v Packs /t REG_MULTI_SZ /d "$1" /f /reg:64'
	Pop $0
	${If} $0 != 0
		SetErrorLevel 6
		Abort "could not write the Packs value"
	${EndIf}
	; ADR-054 N4b: the digest of the DLL just written, before the row is marked complete, so
	; the service never re-describes a row whose binary it would refuse.
	!insertmacro DXR_ALLOWLIST_WRITE
	WriteRegStr   HKLM "${ROW}" "Version"         "${VERSION}"
	; Spec 3.8 step 5 (the row is complete); the mutex goes in .onInstSuccess.
	Call OcRmEnd

	WriteRegStr HKLM "Software\DisplayXR\Plugins\OpenConversion" "InstallPath" "$INSTDIR"
	WriteRegStr HKLM "Software\DisplayXR\Plugins\OpenConversion" "Version" "${VERSION}"

	WriteRegStr   HKLM "${UNINST}" "DisplayName"     "DisplayXR Open Conversion"
	WriteRegStr   HKLM "${UNINST}" "DisplayVersion"  "${VERSION}"
	WriteRegStr   HKLM "${UNINST}" "Publisher"       "DisplayXR"
	WriteRegStr   HKLM "${UNINST}" "DisplayIcon"     "$INSTDIR\displayxr-conversion.ico"
	WriteRegStr   HKLM "${UNINST}" "InstallLocation" "$INSTDIR"
	WriteRegStr   HKLM "${UNINST}" "UninstallString" "$\"$INSTDIR\Uninstall.exe$\""
	WriteRegStr   HKLM "${UNINST}" "QuietUninstallString" "$\"$INSTDIR\Uninstall.exe$\" /S"
	WriteRegDWORD HKLM "${UNINST}" "NoModify" 1
	WriteRegDWORD HKLM "${UNINST}" "NoRepair" 1
SectionEnd

Function un.onInit
	SetRegView 64
	System::Call 'kernel32::CreateMutexW(p 0, i 1, w "Global\DisplayXR-ConvMaintenance-${PROVIDER_ID}") p .r0'
	StrCpy $MaintMutex $0
FunctionEnd

Section "Uninstall"
	SetRegView 64
	; Only this provider row and files. The runtime model store is never touched.
	Call un.OcRmCloseHost
	DeleteRegKey HKLM "${ROW}"
	; ADR-054 N4b: only the allowlist row this installer wrote; rows other installers or
	; register_dev_plugin.bat wrote are left alone.
	!insertmacro DXR_ALLOWLIST_REMOVE
	DeleteRegKey HKLM "Software\DisplayXR\Plugins\OpenConversion"
	DeleteRegKey HKLM "${UNINST}"
	Delete "$INSTDIR\DisplayXR-OpenConversion.dll"
	Delete "$INSTDIR\onnxruntime*.dll"
	Delete "$INSTDIR\DirectML.dll"
	Delete "$INSTDIR\*.models.json"
	Delete "$INSTDIR\dxr-open-*.txt"
	RMDir /r "$INSTDIR\openvino"
	RMDir /r "$INSTDIR\licenses"
	Delete "$INSTDIR\displayxr-conversion.ico"
	Delete "$INSTDIR\Uninstall.exe"
	RMDir "$INSTDIR"
	DeleteRegKey /ifempty HKLM "Software\DisplayXR\Plugins"
	Call un.OcRmEnd
	${If} $MaintMutex != 0
		System::Call 'kernel32::CloseHandle(p $MaintMutex)'
	${EndIf}
SectionEnd
