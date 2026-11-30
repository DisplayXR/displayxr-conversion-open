; Restart Manager steps of the runtime's provider update sequence
; Copyright 2026, The DisplayXR Project
; SPDX-License-Identifier: BSL-1.0
;
; Runtime spec conversion-provider-discovery.md section 3.8, steps 2, 3 and 5. The installer
; owns the maintenance mutex (steps 1 and 6) from .onInit, so the service spawns no host while
; this runs; these functions close the host that is ALREADY running and still maps the
; provider's files, which would otherwise make the first File / Delete of a locked DLL abort
; the install (AllowSkipFiles off, exit 2).
;
;   Call OcRmCloseHost / un.OcRmCloseHost    before the files are written or deleted
;   Call OcRmEnd       / un.OcRmEnd          after (Version written last), before the mutex goes
;
; Close the host, never the service: the provider is satellite-hosted, so Restart Manager lists
; displayxr-conversion-host.exe only. If any holder is displayxr-service.exe (an in-service
; hosting) nothing is closed, the install fails on the locked file as before, and the log says
; why. Nothing is restarted (RmRestart / RegisterApplicationRestart): the service respawns the
; host on demand once the mutex is released.
;
; NSIS has no Restart Manager plug-in; rstrtmgr.dll is called through System. RM_PROCESS_INFO
; is 668 bytes: RM_UNIQUE_PROCESS (dwProcessId at +0, FILETIME), strAppName[256],
; strServiceShortName[64], ApplicationType, AppStatus, TSSessionId, bRestartable.

!define OC_RM_PROCESS_INFO_SIZE 668
!define OC_RM_MAX_HOLDERS 16

Var OcRmSession

!macro OC_RM_FUNCTIONS UN

; Register one file (on the stack) with the open session, if it exists.
Function ${UN}OcRmRegister
	Exch $3
	Push $0
	Push $4
	Push $5
	${If} ${FileExists} "$3"
		System::Call '*(&w${NSIS_MAX_STRLEN} r3) p .r5'
		System::Call '*(p r5) p .r4'
		System::Call 'rstrtmgr::RmRegisterResources(i $OcRmSession, i 1, p r4, i 0, p 0, i 0, p 0) i .r0'
		${If} $0 != 0
			DetailPrint "Restart Manager: could not register $3 (error $0)"
		${EndIf}
		System::Free $4
		System::Free $5
	${EndIf}
	Pop $5
	Pop $4
	Pop $0
	Pop $3
FunctionEnd

Function ${UN}OcRmCloseHost
	Push $0
	Push $1
	Push $2
	Push $6
	Push $7
	Push $8
	Push $9
	StrCpy $OcRmSession ""
	System::Call 'rstrtmgr::RmStartSession(*i .r1, i 0, w .r2) i .r0'
	${If} $0 != 0
		DetailPrint "Restart Manager: no session (error $0); a running conversion host keeps its files"
		Goto done
	${EndIf}
	StrCpy $OcRmSession $1
	Push "$INSTDIR\DisplayXR-OpenConversion.dll"
	Call ${UN}OcRmRegister
	Push "$INSTDIR\onnxruntime.dll"
	Call ${UN}OcRmRegister
	Push "$INSTDIR\DirectML.dll"
	Call ${UN}OcRmRegister

	; Who holds them. $1 = needed, $2 = room, $6 = the RM_PROCESS_INFO array.
	IntOp $7 ${OC_RM_PROCESS_INFO_SIZE} * ${OC_RM_MAX_HOLDERS}
	System::Alloc $7
	Pop $6
	; pnProcInfo is in/out: its own 4-byte cell, read back explicitly. (`*i 16 .r2` never wrote
	; $2 back, so the loop below ran on whatever $2 held -- the session key, read as a number --
	; and walked off the end of the array: an access violation in System.dll, or a garbage holder.)
	System::Call '*(i ${OC_RM_MAX_HOLDERS}) p .r9'
	System::Call 'rstrtmgr::RmGetList(i $OcRmSession, *i .r1, p r9, p r6, *i .r8) i .r0'
	System::Call '*$9(i .r2)'
	System::Free $9
	${If} $2 > ${OC_RM_MAX_HOLDERS}
		StrCpy $2 ${OC_RM_MAX_HOLDERS}
	${EndIf}
	${If} $0 != 0
		DetailPrint "Restart Manager: could not list the holders (error $0)"
		System::Free $6
		Goto done
	${EndIf}
	${If} $2 = 0
		DetailPrint "Restart Manager: nothing holds the provider files"
		System::Free $6
		Goto done
	${EndIf}
	; Never the service: refuse if any holder's image is displayxr-service.exe.
	StrCpy $8 0
	StrCpy $9 0 ; 1 = the service is a holder
	${DoWhile} $8 < $2
		IntOp $7 $8 * ${OC_RM_PROCESS_INFO_SIZE}
		IntOp $7 $6 + $7
		System::Call '*$7(i .r0)'
		DetailPrint "Restart Manager: process $0 holds the provider files"
		System::Call 'kernel32::OpenProcess(i 0x1000, i 0, i r0) p .r7'
		${If} $7 != 0
			System::Call 'kernel32::QueryFullProcessImageNameW(p r7, i 0, w .r0, *i ${NSIS_MAX_STRLEN}) i'
			System::Call 'kernel32::CloseHandle(p r7)'
			StrCpy $0 $0 "" -21
			${If} $0 == "displayxr-service.exe"
				StrCpy $9 1
			${EndIf}
		${EndIf}
		IntOp $8 $8 + 1
	${Loop}
	System::Free $6
	${If} $9 = 1
		DetailPrint "Restart Manager: the DisplayXR service maps the provider (in-service hosting); not closing it"
		Goto done
	${EndIf}
	; Graceful first: the host takes WM_QUERYENDSESSION / ENDSESSION_CLOSEAPP and exits 20.
	System::Call 'rstrtmgr::RmShutdown(i $OcRmSession, i 0, p 0) i .r0'
	${If} $0 != 0
		DetailPrint "Restart Manager: graceful close failed (error $0); forcing"
		System::Call 'rstrtmgr::RmShutdown(i $OcRmSession, i 1, p 0) i .r0'
	${EndIf}
	${If} $0 = 0
		DetailPrint "Restart Manager: closed the conversion host for the update"
	${Else}
		DetailPrint "Restart Manager: could not close the conversion host (error $0)"
	${EndIf}
done:
	Pop $9
	Pop $8
	Pop $7
	Pop $6
	Pop $2
	Pop $1
	Pop $0
FunctionEnd

; Step 5: end the session. Never RmRestart, never start the host or the service.
Function ${UN}OcRmEnd
	${If} $OcRmSession != ""
		System::Call 'rstrtmgr::RmEndSession(i $OcRmSession) i'
		StrCpy $OcRmSession ""
	${EndIf}
FunctionEnd

!macroend
