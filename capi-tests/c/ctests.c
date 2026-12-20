/*
 * The C test suite for flynnel-capi: every check calls the library as a C
 * program does, through include/flynnel.h. A failing check prints its file
 * and line to stderr and the suite goes on, so one run names every failure.
 */

#include <stdio.h>
#include <string.h>

#include "flynnel.h"

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);     \
            failures++;                                                                  \
        }                                                                                \
    } while (0)

/* The detail of the last failing call on this thread, in buf. */
static size_t detail(char *buf, size_t cap) {
    return flynnel_last_error_detail(buf, cap);
}

static int stop_flags(void) {
    int failures = 0;
    flynnel_handle flag = FLYNNEL_HANDLE_NONE;
    bool raised = true;
    char text[160];

    CHECK(flynnel_stop_flag_new(&flag) == FLYNNEL_OK);
    CHECK(flag != FLYNNEL_HANDLE_NONE);
    CHECK(flynnel_stop_flag_is_raised(flag, &raised) == FLYNNEL_OK);
    CHECK(!raised);
    CHECK(flynnel_stop_flag_raise(flag) == FLYNNEL_OK);
    CHECK(flynnel_stop_flag_is_raised(flag, &raised) == FLYNNEL_OK);
    CHECK(raised);
    CHECK(flynnel_stop_flag_lower(flag) == FLYNNEL_OK);
    CHECK(flynnel_stop_flag_is_raised(flag, &raised) == FLYNNEL_OK);
    CHECK(!raised);

    CHECK(flynnel_handle_destroy(flag) == FLYNNEL_OK);
    CHECK(flynnel_stop_flag_raise(flag) == FLYNNEL_E_INVALID_HANDLE);
    CHECK(detail(text, sizeof text) <= sizeof text);
    CHECK(strstr(text, "names no live object") != NULL);
    CHECK(flynnel_handle_destroy(flag) == FLYNNEL_E_INVALID_HANDLE);
    CHECK(flynnel_stop_flag_new(NULL) == FLYNNEL_E_INVALID_ARGUMENT);
    return failures;
}

static int background_scopes(void) {
    int failures = 0;
    flynnel_handle flag = FLYNNEL_HANDLE_NONE;
    uint32_t depth = 99;
    char text[160];

    CHECK(flynnel_stop_flag_new(&flag) == FLYNNEL_OK);
    CHECK(flynnel_background_scope_depth(&depth) == FLYNNEL_OK);
    CHECK(depth == 0);
    CHECK(flynnel_background_scope_enter(FLYNNEL_HANDLE_NONE) == FLYNNEL_OK);
    CHECK(flynnel_background_scope_enter(flag) == FLYNNEL_OK);
    CHECK(flynnel_background_scope_depth(&depth) == FLYNNEL_OK);
    CHECK(depth == 2);
    CHECK(flynnel_background_scope_leave() == FLYNNEL_OK);
    CHECK(flynnel_background_scope_leave() == FLYNNEL_OK);
    CHECK(flynnel_background_scope_leave() == FLYNNEL_E_NO_SCOPE_OPEN);
    CHECK(detail(text, sizeof text) <= sizeof text);
    CHECK(strstr(text, "no background scope open") != NULL);
    CHECK(flynnel_handle_destroy(flag) == FLYNNEL_OK);
    CHECK(flynnel_background_scope_enter(flag) == FLYNNEL_E_INVALID_HANDLE);
    CHECK(flynnel_background_scope_depth(&depth) == FLYNNEL_OK);
    CHECK(depth == 0);
    return failures;
}

static int codes_and_details(void) {
    int failures = 0;
    char cut[4];
    size_t needed;

    CHECK(strcmp(flynnel_strerror(FLYNNEL_OK), "ok") == 0);
    CHECK(strcmp(flynnel_strerror(9999), "unknown code") == 0);
    CHECK(strcmp(flynnel_strerror(FLYNNEL_BACKGROUND_STOPPED), "unknown code") != 0);

    CHECK(flynnel_live_handles(NULL) == FLYNNEL_E_INVALID_ARGUMENT);
    needed = flynnel_last_error_detail(NULL, 0);
    CHECK(needed == sizeof "out is null");
    CHECK(flynnel_last_error_detail(cut, sizeof cut) == needed);
    CHECK(strcmp(cut, "out") == 0);
    return failures;
}

static int versions(void) {
    int failures = 0;
    uint32_t version = flynnel_abi_version();

    CHECK((version >> 16) == FLYNNEL_ABI_VERSION_MAJOR);
    CHECK(((version >> 8) & 0xffu) == FLYNNEL_ABI_VERSION_MINOR);
    CHECK((version & 0xffu) == FLYNNEL_ABI_VERSION_PATCH);
    CHECK(strlen(flynnel_version()) > 0);
    return failures;
}

int flynnel_ctests_run(void) {
    return stop_flags() + background_scopes() + codes_and_details() + versions();
}
