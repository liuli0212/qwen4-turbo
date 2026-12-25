#pragma once
#include <string_view>

namespace q4t {

// One policy per loaded model. Only a generation restarts the idle clock.
struct IdlePolicy {
    int save_seconds, trim_seconds, unload_seconds, slot_seconds;
    double trim_gib;
    bool cold_int8;
    double last_use, retry_after = 0;
    bool saved = false, trimmed = false;

    void used(double now) {
        last_use = now;
        saved = trimmed = false;
    }

    const char* choose(double now, int pressure, double gib, bool persist) const {
        const double idle = now - last_use;
        if (pressure >= 4 && idle > 15) return "EVICT";
        if (pressure >= 2 && idle > 10 && !trimmed) return "DROP";
        if (idle >= unload_seconds) return "UNLOAD";
        if (!trimmed && idle >= trim_seconds && gib > trim_gib)
            return cold_int8 ? "PACK" : "TRIM";
        if (persist && idle >= save_seconds && !saved && now >= retry_after)
            return "IDLESAVE";
        if (slot_seconds > 0 && idle >= 5) return "RECLAIM";
        return "NONE";
    }

    void record(std::string_view action, bool ok, double now) {
        if (action == "DROP" || action == "TRIM" || action == "PACK") trimmed = true;
        if (action == "SAVE" || action == "IDLESAVE" || action == "TRIM" || action == "PACK") {
            if (ok) saved = true;
            else retry_after = now + 60;
        }
    }
};

} // namespace q4t
