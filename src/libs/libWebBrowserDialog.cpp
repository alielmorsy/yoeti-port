#include "common/abi.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>

namespace Libs {

LIB_NAME("WebBrowserDialog", "WebBrowserDialog");

namespace WebBrowserDialog {

constexpr int WEB_BROWSER_DIALOG_STATUS_NONE     = 0;
constexpr int WEB_BROWSER_DIALOG_STATUS_FINISHED = 3;

constexpr int WEB_BROWSER_DIALOG_ERROR_NOT_INITIALIZED = static_cast<int>(0x80B80003u);
constexpr int WEB_BROWSER_DIALOG_ERROR_ARG_NULL        = static_cast<int>(0x80B8000Du);

static std::atomic<int> g_status = WEB_BROWSER_DIALOG_STATUS_NONE;

// Initialize and Terminate are in libNet.cpp.
void SetStatus(int status) {
	g_status = status;
}

static int KYTY_SYSV_ABI WebBrowserDialogGetStatus() {
	PRINT_NAME();

	return g_status;
}

// No browser is shown: the dialog finishes at once, as if the user closed it.
static int KYTY_SYSV_ABI WebBrowserDialogOpen(const void* param) {
	PRINT_NAME();

	LOGF("\t param = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(param));

	if (g_status == WEB_BROWSER_DIALOG_STATUS_NONE) {
		return WEB_BROWSER_DIALOG_ERROR_NOT_INITIALIZED;
	}
	if (param == nullptr) {
		return WEB_BROWSER_DIALOG_ERROR_ARG_NULL;
	}
	g_status = WEB_BROWSER_DIALOG_STATUS_FINISHED;

	return OK;
}

} // namespace WebBrowserDialog

LIB_DEFINE(InitWebBrowserDialog_1) {
	LIB_FUNC("CFTG6a8TjOU", WebBrowserDialog::WebBrowserDialogGetStatus);
	LIB_FUNC("h1dR-t5ISgg", WebBrowserDialog::WebBrowserDialogGetStatus);
	LIB_FUNC("FraP7debcdg", WebBrowserDialog::WebBrowserDialogOpen);
}

} // namespace Libs
