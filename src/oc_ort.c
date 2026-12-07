// Copyright 2026, The DisplayXR Project
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  ONNX Runtime glue, see oc_ort.h.
 */

#include "oc_ort.h"
#include "oc_platform.h"

#include <onnxruntime_c_api.h>

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define COBJMACROS
#include <dxgi1_4.h>
#include <dml_provider_factory.h>
#endif

//! What ONNX Runtime said about the last Core ML partitioning (written by the log callback).
struct oc_ep_report
{
	bool valid;
	uint32_t taken, total, partitions;
};

struct oc_ort
{
	void *lib;
	const OrtApi *api;
	OrtEnv *env;
	char version[32];
	bool has_dml;
	bool has_coreml;
	OrtLoggingLevel print_level;
	//! Session creation is one [S] call at a time, so one slot suffices.
	struct oc_ep_report report;
	//! Non-NULL while a diagnostics session is created: ort_log parses the placement report into it.
	struct oc_place_report *capture;
};

struct oc_session
{
	struct oc_ort *ort;
	OrtSession *session;
	OrtMemoryInfo *cpu_mem;
	OrtMemoryInfo *device_mem; //!< where a temporal cache lives between frames
	enum oc_ep ep;
	struct oc_ep_report report;
	struct oc_place_report *place; //!< diagnostics: the placement report (NULL unless asked for)
	bool profiling;                //!< diagnostics: ONNX Runtime profiles this session's runs
};

struct oc_temporal
{
	const OrtApi *api;
	OrtValue *cache;    //!< the previous frame's cache_out (on the session's device)
	OrtIoBinding *bind; //!< reused per frame
	OrtSession *session;
};

const char *
oc_ort_library_name(void)
{
#if defined(_WIN32)
	return "onnxruntime.dll";
#elif defined(__APPLE__)
	return "libonnxruntime.dylib";
#else
	return "libonnxruntime.so.1";
#endif
}

uint32_t
oc_ort_api_floor(void)
{
	return ORT_API_VERSION;
}

//! The unsigned number after @p key in @p msg; false when absent.
static bool
number_after(const char *msg, const char *key, uint32_t *out)
{
	const char *at = strstr(msg, key);
	if (at == NULL) {
		return false;
	}
	char *end = NULL;
	const unsigned long v = strtoul(at + strlen(key), &end, 10);
	if (end == at + strlen(key)) {
		return false;
	}
	*out = (uint32_t)v;
	return true;
}

static void ORT_API_CALL
ort_log(void *param,
        OrtLoggingLevel severity,
        const char *category,
        const char *logid,
        const char *code_location,
        const char *message)
{
	(void)category;
	(void)logid;
	(void)code_location;
	struct oc_ort *o = (struct oc_ort *)param;
	if (message == NULL) {
		message = "";
	}
	// The Core ML EP's partitioning summary (INFO for one partition, WARNING for
	// several): how much of the graph Core ML took.
	if (o != NULL && strstr(message, "CoreMLExecutionProvider::GetCapability") != NULL) {
		struct oc_ep_report r = {0};
		r.valid = number_after(message, "number of partitions supported by CoreML: ", &r.partitions) &&
		          number_after(message, "number of nodes in the graph: ", &r.total) &&
		          number_after(message, "number of nodes supported by CoreML: ", &r.taken);
		if (r.valid) {
			o->report = r;
		}
	}
	if (o != NULL && o->capture != NULL) {
		(void)oc_place_feed(o->capture, message);
	}
	if (o == NULL || severity >= o->print_level) {
		fprintf(stderr, "[open-conversion] onnxruntime: %s\n", message);
	}
}

//! Consumes @p st. Returns true when there was no error.
static bool
status_ok(const OrtApi *api, OrtStatus *st, char *err, size_t err_size)
{
	if (st == NULL) {
		return true;
	}
	if (err != NULL && err_size > 0) {
		snprintf(err, err_size, "%s", api->GetErrorMessage(st));
	}
	api->ReleaseStatus(st);
	return false;
}

static bool
contains_ci(const char *hay, const char *needle)
{
	const size_t n = strlen(needle);
	for (const char *h = hay; *h != '\0'; h++) {
		size_t i = 0;
		while (i < n && h[i] != '\0' && tolower((unsigned char)h[i]) == tolower((unsigned char)needle[i])) {
			i++;
		}
		if (i == n) {
			return true;
		}
	}
	return false;
}

//! Classify an ONNX Runtime error message (it carries the HRESULT for DirectML).
//! "float16", "float32", ... for an error message.
static const char *
elem_type_name(ONNXTensorElementDataType t)
{
	switch (t) {
	case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
	case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
	case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return "bfloat16";
	case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
	case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
	case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
	case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "uint8";
	default: return "not float32";
	}
}

static enum oc_run_status
classify(const char *msg)
{
	if (msg == NULL) {
		return OC_RUN_FAILED;
	}
	// DXGI_ERROR_DEVICE_REMOVED / _HUNG / _RESET.
	if (contains_ci(msg, "887a0005") || contains_ci(msg, "887a0006") || contains_ci(msg, "887a0007") ||
	    contains_ci(msg, "device removed") || contains_ci(msg, "device_removed")) {
		return OC_RUN_DEVICE_LOST;
	}
	// E_OUTOFMEMORY, allocator failures.
	if (contains_ci(msg, "8007000e") || contains_ci(msg, "out of memory") ||
	    contains_ci(msg, "failed to allocate") || contains_ci(msg, "bad allocation")) {
		return OC_RUN_OUT_OF_MEMORY;
	}
	return OC_RUN_FAILED;
}

#define TRY(EXPR)                                                                                                      \
	do {                                                                                                           \
		if (!status_ok(api, (EXPR), err, err_size)) {                                                          \
			goto fail;                                                                                     \
		}                                                                                                      \
	} while (0)

enum oc_ort_status
oc_ort_load(const char *lib_path, enum oc_ort_log log, struct oc_ort **out, char *detail, size_t detail_size)
{
	*out = NULL;
	if (!oc_file_exists(lib_path)) {
		snprintf(detail, detail_size, "ONNX Runtime not found (%s)", lib_path != NULL ? lib_path : "-");
		return OC_ORT_ABSENT;
	}
	char err[160];
	void *lib = oc_lib_open(lib_path, err, sizeof(err));
	if (lib == NULL) {
		snprintf(detail, detail_size, "ONNX Runtime did not load: %s", err);
		return OC_ORT_BROKEN;
	}
	typedef const OrtApiBase *(ORT_API_CALL * get_base_fn)(void);
	get_base_fn get_base = (get_base_fn)oc_lib_sym(lib, "OrtGetApiBase");
	const OrtApiBase *base = get_base != NULL ? get_base() : NULL;
	if (base == NULL) {
		snprintf(detail, detail_size, "ONNX Runtime has no OrtGetApiBase");
		return OC_ORT_BROKEN; // the library stays mapped: unloading ONNX Runtime is not supported
	}
	const char *ver = base->GetVersionString != NULL ? base->GetVersionString() : "?";
	const OrtApi *api = base->GetApi(ORT_API_VERSION);
	if (api == NULL) {
		snprintf(detail, detail_size, "ONNX Runtime %s is older than the supported API %u", ver,
		         (unsigned)ORT_API_VERSION);
		return OC_ORT_TOO_OLD;
	}
	struct oc_ort *o = (struct oc_ort *)calloc(1, sizeof(*o));
	if (o == NULL) {
		snprintf(detail, detail_size, "out of memory");
		return OC_ORT_BROKEN;
	}
	o->lib = lib;
	o->api = api;
	oc_copy_str(o->version, sizeof(o->version), ver);
	o->print_level = log == OC_ORT_LOG_VERBOSE ? ORT_LOGGING_LEVEL_VERBOSE
	                 : log == OC_ORT_LOG_INFO  ? ORT_LOGGING_LEVEL_INFO
	                                           : ORT_LOGGING_LEVEL_WARNING;
	// At least INFO, so the Core ML partitioning summary reaches ort_log; only
	// print_level and above is printed. ONNX Runtime logs nothing per run at INFO.
	const OrtLoggingLevel env_level =
	    o->print_level < ORT_LOGGING_LEVEL_INFO ? o->print_level : ORT_LOGGING_LEVEL_INFO;
	OrtStatus *st = api->CreateEnvWithCustomLogger(ort_log, o, env_level, "open-conversion", &o->env);
	if (!status_ok(api, st, err, sizeof(err))) {
		snprintf(detail, detail_size, "ONNX Runtime %s: environment failed: %s", ver, err);
		free(o);
		return OC_ORT_BROKEN;
	}
	char **providers = NULL;
	int count = 0;
	if (api->GetAvailableProviders(&providers, &count) == NULL) {
		for (int i = 0; i < count; i++) {
			if (strcmp(providers[i], "DmlExecutionProvider") == 0) {
				o->has_dml = true;
			}
			if (strcmp(providers[i], "CoreMLExecutionProvider") == 0) {
				o->has_coreml = true;
			}
		}
		(void)status_ok(api, api->ReleaseAvailableProviders(providers, count), NULL, 0);
	}
	snprintf(detail, detail_size, "ONNX Runtime %s%s", ver,
	         o->has_dml      ? " (DirectML)"
	         : o->has_coreml ? " (Core ML)"
	                         : "");
	*out = o;
	return OC_ORT_OK;
}

const char *
oc_ort_version(const struct oc_ort *ort)
{
	return ort != NULL ? ort->version : "";
}

bool
oc_ort_has_dml(const struct oc_ort *ort)
{
	return ort != NULL && ort->has_dml;
}

bool
oc_ort_has_coreml(const struct oc_ort *ort)
{
	return ort != NULL && ort->has_coreml;
}

bool
oc_dml_pick_adapter(uint64_t preferred_luid, uint64_t avoid_luid, int *out_index, uint64_t *out_luid)
{
#ifdef _WIN32
	IDXGIFactory1 *f = NULL;
	if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory1, (void **)&f))) {
		return false;
	}
	int first = -1, pref = -1;
	uint64_t first_luid = 0, pref_luid = 0;
	IDXGIAdapter1 *a = NULL;
	for (UINT i = 0; IDXGIFactory1_EnumAdapters1(f, i, &a) == S_OK; i++) {
		DXGI_ADAPTER_DESC1 d;
		if (SUCCEEDED(IDXGIAdapter1_GetDesc1(a, &d)) && (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
			const uint64_t luid =
			    ((uint64_t)(uint32_t)d.AdapterLuid.HighPart << 32) | d.AdapterLuid.LowPart;
			if (luid != avoid_luid || avoid_luid == 0) {
				if (first < 0) {
					first = (int)i;
					first_luid = luid;
				}
				if (preferred_luid != 0 && luid == preferred_luid) {
					pref = (int)i;
					pref_luid = luid;
				}
			}
		}
		IDXGIAdapter1_Release(a);
	}
	IDXGIFactory1_Release(f);
	if (pref >= 0) {
		*out_index = pref;
		*out_luid = pref_luid;
		return true;
	}
	if (first >= 0) {
		*out_index = first;
		*out_luid = first_luid;
		return true;
	}
	return false;
#else
	(void)preferred_luid;
	(void)avoid_luid;
	(void)out_index;
	(void)out_luid;
	return false;
#endif
}

uint32_t
oc_dxgi_list_adapters(struct oc_dxgi_adapter *out, uint32_t max)
{
#ifdef _WIN32
	IDXGIFactory1 *f = NULL;
	if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory1, (void **)&f))) {
		return 0;
	}
	uint32_t n = 0;
	IDXGIAdapter1 *a = NULL;
	for (UINT i = 0; n < max && IDXGIFactory1_EnumAdapters1(f, i, &a) == S_OK; i++) {
		DXGI_ADAPTER_DESC1 d;
		if (SUCCEEDED(IDXGIAdapter1_GetDesc1(a, &d))) {
			struct oc_dxgi_adapter *o = &out[n++];
			memset(o, 0, sizeof(*o));
			if (WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, o->name, (int)sizeof(o->name), NULL,
			                        NULL) == 0) {
				snprintf(o->name, sizeof(o->name), "adapter %u", (unsigned)i);
			}
			o->vendor_id = d.VendorId;
			o->dedicated_mb = (uint64_t)d.DedicatedVideoMemory >> 20;
			o->software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
			o->index = (int)i;
			o->luid = ((uint64_t)(uint32_t)d.AdapterLuid.HighPart << 32) | d.AdapterLuid.LowPart;
		}
		IDXGIAdapter1_Release(a);
	}
	IDXGIFactory1_Release(f);
	return n;
#else
	(void)out;
	(void)max;
	return 0;
#endif
}

bool
oc_gpu_memory(uint64_t luid, struct oc_gpu_mem *out)
{
	memset(out, 0, sizeof(*out));
#ifdef _WIN32
	if (luid == 0) {
		return false;
	}
	IDXGIFactory4 *f = NULL;
	if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory4, (void **)&f))) {
		return false;
	}
	LUID l;
	l.LowPart = (DWORD)(luid & 0xffffffffu);
	l.HighPart = (LONG)(uint32_t)(luid >> 32);
	IDXGIAdapter3 *a = NULL;
	bool ok = false;
	if (SUCCEEDED(IDXGIFactory4_EnumAdapterByLuid(f, l, &IID_IDXGIAdapter3, (void **)&a))) {
		DXGI_QUERY_VIDEO_MEMORY_INFO local, nonlocal;
		if (SUCCEEDED(IDXGIAdapter3_QueryVideoMemoryInfo(a, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) &&
		    SUCCEEDED(
		        IDXGIAdapter3_QueryVideoMemoryInfo(a, 0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal))) {
			out->local_usage_mb = local.CurrentUsage >> 20;
			out->local_budget_mb = local.Budget >> 20;
			out->nonlocal_usage_mb = nonlocal.CurrentUsage >> 20;
			out->nonlocal_budget_mb = nonlocal.Budget >> 20;
			ok = true;
		}
		IDXGIAdapter3_Release(a);
	}
	IDXGIFactory4_Release(f);
	return ok;
#else
	(void)luid;
	return false;
#endif
}

enum oc_run_status
oc_session_create(struct oc_ort *ort,
                  const char *path,
                  enum oc_ep ep,
                  const struct oc_ep_config *epc,
                  int threads,
                  enum oc_graph_opt opt,
                  struct oc_session **out,
                  char *err,
                  size_t err_size)
{
	*out = NULL;
	const OrtApi *api = ort->api;
	OrtSessionOptions *opts = NULL;
	struct oc_session *s = (struct oc_session *)calloc(1, sizeof(*s));
	if (s == NULL) {
		snprintf(err, err_size, "out of memory");
		return OC_RUN_OUT_OF_MEMORY;
	}
	s->ort = ort;
	s->ep = ep;
	TRY(api->CreateSessionOptions(&opts));
	TRY(api->SetSessionGraphOptimizationLevel(opts, opt == OC_OPT_ALL        ? ORT_ENABLE_ALL
	                                                : opt == OC_OPT_EXTENDED ? ORT_ENABLE_EXTENDED
	                                                                         : ORT_ENABLE_BASIC));
	TRY(api->SetInterOpNumThreads(opts, 1));
	if (threads > 0) {
		TRY(api->SetIntraOpNumThreads(opts, threads));
	}
	if (epc->diag_placement) {
		// The placement report is logged at VERBOSE by the session's own logger; ort_log
		// parses it and prints only what ORT_LOG asks for.
		s->place = (struct oc_place_report *)calloc(1, sizeof(*s->place));
		if (s->place != NULL) {
			TRY(api->SetSessionLogSeverityLevel(opts, ORT_LOGGING_LEVEL_VERBOSE));
		}
	}
	if (epc->profile_prefix != NULL && epc->profile_prefix[0] != '\0') {
#ifdef _WIN32
		wchar_t wprefix[1024];
		if (MultiByteToWideChar(CP_UTF8, 0, epc->profile_prefix, -1, wprefix, 1024) == 0) {
			snprintf(err, err_size, "bad profile path");
			goto fail;
		}
		TRY(api->EnableProfiling(opts, wprefix));
#else
		TRY(api->EnableProfiling(opts, epc->profile_prefix));
#endif
		s->profiling = true;
	}
	if (ep == OC_EP_DML) {
#ifdef _WIN32
		// DirectML requires these two (onnxruntime DirectML EP documentation).
		TRY(api->DisableMemPattern(opts));
		TRY(api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL));
		const OrtDmlApi *dml = NULL;
		TRY(api->GetExecutionProviderApi("DML", ORT_API_VERSION, (const void **)&dml));
		if (dml == NULL) {
			snprintf(err, err_size, "no DirectML API in this ONNX Runtime");
			goto fail;
		}
		TRY(dml->SessionOptionsAppendExecutionProvider_DML(opts, epc->dml_device));
		// Device id 0, not dml_device: the DirectML EP registers its allocator as
		// device 0 whichever adapter the session runs on (the adapter is chosen by
		// the append above). With the adapter's DXGI index here, a session on any
		// adapter but 0 fails its first temporal run with "Failed to find allocator
		// for device", and depth-video falls back to the CPU (issue #24).
		TRY(api->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &s->device_mem));
#else
		snprintf(err, err_size, "DirectML is Windows-only");
		goto fail;
#endif
	}
	if (ep == OC_EP_COREML) {
#ifdef __APPLE__
		// The ML Program format (Core ML 5+: fp16 / fp32 typed ops, the GPU and the
		// Neural Engine); the NeuralNetwork default is the legacy format. Inputs and
		// outputs stay in CPU memory: Core ML copies them, so a temporal cache is
		// bound to CPU memory (device_mem stays NULL).
		static const char *const units[] = {"ALL", "CPUAndGPU", "CPUAndNeuralEngine", "CPUOnly"};
		const char *keys[4], *vals[4];
		size_t n = 0;
		keys[n] = "ModelFormat";
		vals[n++] = "MLProgram";
		keys[n] = "MLComputeUnits";
		vals[n++] = units[(unsigned)epc->coreml_units < 4u ? (unsigned)epc->coreml_units : 0u];
		keys[n] = "AllowLowPrecisionAccumulationOnGPU";
		vals[n++] = "1";
		if (epc->coreml_cache_dir != NULL && epc->coreml_cache_dir[0] != '\0') {
			keys[n] = "ModelCacheDirectory";
			vals[n++] = epc->coreml_cache_dir;
		}
		TRY(api->SessionOptionsAppendExecutionProvider(opts, "CoreML", keys, vals, n));
#else
		snprintf(err, err_size, "Core ML is macOS-only");
		goto fail;
#endif
	}
	TRY(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->cpu_mem));
	ort->capture = s->place;
#ifdef _WIN32
	{
		wchar_t wpath[1024];
		if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 1024) == 0) {
			ort->capture = NULL;
			snprintf(err, err_size, "bad model path");
			goto fail;
		}
		OrtStatus *cst = api->CreateSession(ort->env, wpath, opts, &s->session);
		ort->capture = NULL;
		TRY(cst);
	}
#else
	memset(&ort->report, 0, sizeof(ort->report));
	OrtStatus *cst = api->CreateSession(ort->env, path, opts, &s->session);
	ort->capture = NULL;
	TRY(cst);
	if (ep == OC_EP_COREML) {
		s->report = ort->report;
	}
#endif
	api->ReleaseSessionOptions(opts);
	*out = s;
	return OC_RUN_OK;

fail:
	if (opts != NULL) {
		api->ReleaseSessionOptions(opts);
	}
	oc_session_destroy(s);
	return classify(err);
}

void
oc_session_destroy(struct oc_session *s)
{
	if (s == NULL) {
		return;
	}
	const OrtApi *api = s->ort->api;
	if (s->session != NULL) {
		api->ReleaseSession(s->session);
	}
	if (s->cpu_mem != NULL) {
		api->ReleaseMemoryInfo(s->cpu_mem);
	}
	if (s->device_mem != NULL) {
		api->ReleaseMemoryInfo(s->device_mem);
	}
	free(s->place);
	free(s);
}

const struct oc_place_report *
oc_session_placement(const struct oc_session *s)
{
	return s != NULL ? s->place : NULL;
}

bool
oc_session_end_profiling(struct oc_session *s, char *path, size_t path_size)
{
	if (s == NULL || !s->profiling || s->session == NULL) {
		return false;
	}
	const OrtApi *api = s->ort->api;
	s->profiling = false;
	OrtAllocator *alloc = NULL;
	char *name = NULL;
	if (!status_ok(api, api->GetAllocatorWithDefaultOptions(&alloc), NULL, 0) ||
	    !status_ok(api, api->SessionEndProfiling(s->session, alloc, &name), NULL, 0) || name == NULL) {
		return false;
	}
	oc_copy_str(path, path_size, name);
	(void)status_ok(api, api->AllocatorFree(alloc, name), NULL, 0);
	return true;
}

bool
oc_session_ep_nodes(const struct oc_session *s, uint32_t *taken, uint32_t *total, uint32_t *partitions)
{
	if (s == NULL || !s->report.valid) {
		return false;
	}
	*taken = s->report.taken;
	*total = s->report.total;
	*partitions = s->report.partitions;
	return true;
}

//! The last two dims of a float tensor; false unless it is [..., h, w] with leading 1s.
static bool
map_dims(const OrtApi *api, OrtValue *v, uint32_t *w, uint32_t *h, char *err, size_t err_size)
{
	OrtTensorTypeAndShapeInfo *info = NULL;
	if (!status_ok(api, api->GetTensorTypeAndShape(v, &info), err, err_size)) {
		return false;
	}
	size_t n = 0;
	int64_t dims[8] = {0};
	bool ok = status_ok(api, api->GetDimensionsCount(info, &n), err, err_size) && n >= 2 && n <= 8 &&
	          status_ok(api, api->GetDimensions(info, dims, n), err, err_size);
	ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
	ok = ok && status_ok(api, api->GetTensorElementType(info, &type), err, err_size);
	api->ReleaseTensorTypeAndShapeInfo(info);
	if (!ok) {
		return false;
	}
	for (size_t i = 0; i + 2 < n; i++) {
		if (dims[i] != 1) {
			snprintf(err, err_size, "output has a batch / channel dim of %lld", (long long)dims[i]);
			return false;
		}
	}
	if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || dims[n - 1] <= 0 || dims[n - 2] <= 0) {
		snprintf(err, err_size, "output is not a float map");
		return false;
	}
	*w = (uint32_t)dims[n - 1];
	*h = (uint32_t)dims[n - 2];
	return true;
}

enum oc_run_status
oc_session_run_image(struct oc_session *s,
                     const char *in_name,
                     const float *chw,
                     uint32_t w,
                     uint32_t h,
                     const char *out_name,
                     float *out,
                     size_t out_capacity,
                     uint32_t *out_w,
                     uint32_t *out_h,
                     char *err,
                     size_t err_size)
{
	const OrtApi *api = s->ort->api;
	OrtValue *in = NULL, *res = NULL;
	const int64_t shape[4] = {1, 3, (int64_t)h, (int64_t)w};
	float *data = NULL;
	uint32_t mw = 0, mh = 0;
	TRY(api->CreateTensorWithDataAsOrtValue(s->cpu_mem, (void *)chw, (size_t)w * h * 3u * sizeof(float), shape, 4,
	                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in));
	const char *in_names[1] = {in_name};
	const char *out_names[1] = {out_name};
	const OrtValue *ins[1] = {in};
	TRY(api->Run(s->session, NULL, in_names, ins, 1, out_names, 1, &res));
	if (!map_dims(api, res, &mw, &mh, err, err_size)) {
		goto fail;
	}
	if ((size_t)mw * mh > out_capacity) {
		snprintf(err, err_size, "output %ux%u exceeds the buffer", mw, mh);
		goto fail;
	}
	TRY(api->GetTensorMutableData(res, (void **)&data));
	memcpy(out, data, (size_t)mw * mh * sizeof(float));
	*out_w = mw;
	*out_h = mh;
	api->ReleaseValue(res);
	api->ReleaseValue(in);
	return OC_RUN_OK;

fail:
	if (res != NULL) {
		api->ReleaseValue(res);
	}
	if (in != NULL) {
		api->ReleaseValue(in);
	}
	return classify(err);
}

static void
release_values(const OrtApi *api, OrtValue **v, uint32_t n)
{
	for (uint32_t i = 0; i < n; i++) {
		if (v[i] != NULL) {
			api->ReleaseValue(v[i]);
			v[i] = NULL;
		}
	}
}

enum oc_run_status
oc_session_run_named(struct oc_session *s,
                     const struct oc_tensor_in *in,
                     uint32_t in_count,
                     struct oc_tensor_out *out,
                     uint32_t out_count,
                     char *err,
                     size_t err_size)
{
	const OrtApi *api = s->ort->api;
	enum
	{
		MAX_IO = 8
	};
	OrtValue *ins[MAX_IO] = {0}, *res[MAX_IO] = {0};
	const char *in_names[MAX_IO], *out_names[MAX_IO];
	if (in_count > MAX_IO || out_count > MAX_IO) {
		snprintf(err, err_size, "too many tensors");
		return OC_RUN_FAILED;
	}
	for (uint32_t i = 0; i < in_count; i++) {
		size_t n = 1;
		for (uint32_t d = 0; d < in[i].rank; d++) {
			n *= (size_t)in[i].shape[d];
		}
		in_names[i] = in[i].name;
		TRY(api->CreateTensorWithDataAsOrtValue(s->cpu_mem, (void *)in[i].data, n * sizeof(float), in[i].shape,
		                                        in[i].rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &ins[i]));
	}
	for (uint32_t i = 0; i < out_count; i++) {
		out_names[i] = out[i].name;
	}
	TRY(api->Run(s->session, NULL, in_names, (const OrtValue *const *)ins, in_count, out_names, out_count, res));
	for (uint32_t i = 0; i < out_count; i++) {
		OrtTensorTypeAndShapeInfo *info = NULL;
		size_t count = 0;
		ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
		float *data = NULL;
		TRY(api->GetTensorTypeAndShape(res[i], &info));
		const bool ok = status_ok(api, api->GetTensorShapeElementCount(info, &count), err, err_size) &&
		                status_ok(api, api->GetTensorElementType(info, &type), err, err_size);
		api->ReleaseTensorTypeAndShapeInfo(info);
		if (!ok) {
			goto fail;
		}
		if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
			// A model problem, not a device one: e.g. an fp16 build whose graph outputs were
			// left float16 (export_sharp.py before 1.3.0). Name it so the log says so.
			snprintf(err, err_size,
			         "output %s is %s (ONNX element type %d), but this provider reads float32: the model's "
			         "graph outputs must be float32 (rebuild it with the current export script)",
			         out[i].name, elem_type_name(type), (int)type);
			goto fail;
		}
		if (count > out[i].capacity) {
			snprintf(err, err_size, "output %s: %zu elements (capacity %zu floats)", out[i].name, count,
			         out[i].capacity);
			goto fail;
		}
		TRY(api->GetTensorMutableData(res[i], (void **)&data));
		memcpy(out[i].data, data, count * sizeof(float));
		out[i].count = count;
	}
	release_values(api, res, MAX_IO);
	release_values(api, ins, MAX_IO);
	return OC_RUN_OK;

fail:
	release_values(api, res, MAX_IO);
	release_values(api, ins, MAX_IO);
	return classify(err);
}

enum oc_run_status
oc_temporal_run(struct oc_session *s,
                struct oc_temporal **state,
                const struct oc_temporal_io *io,
                const float *chw,
                uint32_t w,
                uint32_t h,
                bool first,
                float *out,
                size_t out_capacity,
                uint32_t *out_w,
                uint32_t *out_h,
                char *err,
                size_t err_size)
{
	const OrtApi *api = s->ort->api;
	OrtValue *in = NULL, *flag = NULL, *zero = NULL, *res = NULL;
	OrtValue **bound = NULL;
	size_t bound_count = 0;
	float *zero_buf = NULL;
	OrtAllocator *alloc = NULL;
	float *data = NULL;
	uint32_t mw = 0, mh = 0;
	float first_value = first ? 1.0f : 0.0f;

	struct oc_temporal *t = *state;
	if (t == NULL) {
		t = (struct oc_temporal *)calloc(1, sizeof(*t));
		if (t == NULL) {
			snprintf(err, err_size, "out of memory");
			return OC_RUN_OUT_OF_MEMORY;
		}
		t->api = api;
		t->session = s->session;
		if (!status_ok(api, api->CreateIoBinding(s->session, &t->bind), err, err_size)) {
			free(t);
			return classify(err);
		}
		*state = t;
	}

	const int64_t ishape[4] = {1, 3, (int64_t)h, (int64_t)w};
	const int64_t fshape[1] = {1};
	TRY(api->CreateTensorWithDataAsOrtValue(s->cpu_mem, (void *)chw, (size_t)w * h * 3u * sizeof(float), ishape, 4,
	                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in));
	TRY(api->CreateTensorWithDataAsOrtValue(s->cpu_mem, &first_value, sizeof(float), fshape, 1,
	                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &flag));
	const OrtValue *cache = t->cache;
	if (cache == NULL) {
		// No history yet: any finite cache of the right shape works, because the
		// model selects its fresh state when is_first is set. Zeros, freed after
		// this run (the cache_out of this frame replaces it).
		size_t n = 1;
		for (uint32_t i = 0; i < io->cache_rank; i++) {
			n *= (size_t)io->cache_shape[i];
		}
		zero_buf = (float *)calloc(n, sizeof(float));
		if (zero_buf == NULL) {
			snprintf(err, err_size, "out of memory (temporal cache)");
			goto fail;
		}
		TRY(api->CreateTensorWithDataAsOrtValue(s->cpu_mem, zero_buf, n * sizeof(float), io->cache_shape,
		                                        io->cache_rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &zero));
		cache = zero;
		first_value = 1.0f; // a stream's first frame is always first
	}

	api->ClearBoundInputs(t->bind);
	api->ClearBoundOutputs(t->bind);
	TRY(api->BindInput(t->bind, io->image, in));
	TRY(api->BindInput(t->bind, io->cache_in, cache));
	TRY(api->BindInput(t->bind, io->is_first, flag));
	TRY(api->BindOutputToDevice(t->bind, io->depth, s->cpu_mem));
	// The cache stays on the session's device between frames (no PCIe round trip).
	TRY(api->BindOutputToDevice(t->bind, io->cache_out, s->device_mem != NULL ? s->device_mem : s->cpu_mem));
	TRY(api->RunWithBinding(t->session, NULL, t->bind));
	TRY(api->GetAllocatorWithDefaultOptions(&alloc));
	TRY(api->GetBoundOutputValues(t->bind, alloc, &bound, &bound_count));
	if (bound_count != 2) {
		snprintf(err, err_size, "expected 2 bound outputs, got %zu", bound_count);
		goto fail;
	}
	res = bound[0];
	if (!map_dims(api, res, &mw, &mh, err, err_size)) {
		goto fail;
	}
	if ((size_t)mw * mh > out_capacity) {
		snprintf(err, err_size, "output %ux%u exceeds the buffer", mw, mh);
		goto fail;
	}
	TRY(api->GetTensorMutableData(res, (void **)&data));
	memcpy(out, data, (size_t)mw * mh * sizeof(float));
	*out_w = mw;
	*out_h = mh;

	// Rotate the cache: this frame's cache_out is the next frame's cache_in.
	if (t->cache != NULL) {
		api->ReleaseValue(t->cache);
	}
	t->cache = bound[1];
	bound[1] = NULL;
	api->ReleaseValue(res);
	res = NULL;
	(void)status_ok(api, api->AllocatorFree(alloc, bound), NULL, 0);
	bound = NULL;
	// Drop the binding's references to this frame's inputs before freeing them.
	api->ClearBoundInputs(t->bind);
	api->ClearBoundOutputs(t->bind);
	api->ReleaseValue(in);
	api->ReleaseValue(flag);
	if (zero != NULL) {
		api->ReleaseValue(zero);
	}
	free(zero_buf);
	return OC_RUN_OK;

fail:
	if (bound != NULL) {
		for (size_t i = 0; i < bound_count; i++) {
			if (bound[i] != NULL) {
				api->ReleaseValue(bound[i]);
			}
		}
		(void)status_ok(api, api->AllocatorFree(alloc, bound), NULL, 0);
	} else if (res != NULL) {
		api->ReleaseValue(res);
	}
	if (t->bind != NULL) {
		api->ClearBoundInputs(t->bind);
		api->ClearBoundOutputs(t->bind);
	}
	if (in != NULL) {
		api->ReleaseValue(in);
	}
	if (flag != NULL) {
		api->ReleaseValue(flag);
	}
	if (zero != NULL) {
		api->ReleaseValue(zero);
	}
	free(zero_buf);
	return classify(err);
}

void
oc_temporal_destroy(struct oc_temporal *t)
{
	if (t == NULL) {
		return;
	}
	if (t->bind != NULL) {
		t->api->ReleaseIoBinding(t->bind);
	}
	if (t->cache != NULL) {
		t->api->ReleaseValue(t->cache);
	}
	free(t);
}
