#pragma once

// A start that gets no graphics card (host/gpu.cpp), and what the player is
// told about it.
//
// Why. A driver needs a little of the card's memory before it can list the
// card. With another program holding all of it NVIDIA's driver had none to
// give and listed no card at all, a second after the same start's first look
// had found it with 9 GB free (an RTX 4070 under Linux, 2026-12-27); a minute
// later the memory was free again. bbhost went on without a card: a window
// with no picture, and a crash at the first memory the game handed to the
// card. With another driver installed its devices are still listed - the
// processor's own GPU, or a software renderer, which some Linux systems
// install by themselves - and the start would run on that without a word.
//
// How. Where the driver lists no card, a lesser device than this start has
// seen, or only a software renderer nobody asked for, the start looks again
// twice a second, for ten seconds over all of its looks together. The same
// where the driver can't start the card for the moment. What looking again
// can't change ends it at once: no Vulkan driver, a card the game can't run
// on. A window without a card would never show a picture, so bbhost then says
// which of these it was and ends before the game starts (main.cpp,
// no_picture_exit).
//
// Rules and texts only, no clock and no Vulkan of its own:
// tests/gpu_search_test.cpp.

#include <algorithm>
#include <string>
#include <vector>

namespace gpu_search {

// VkResult's numbers (gpu.cpp holds them against Vulkan's own).
inline constexpr int kOk = 0, kNoHostMemory = -1, kNoCardMemory = -2, kNotStarted = -3, kLost = -4, kNoExtension = -7, kNoFeature = -8,
                     kNoDriver = -9;

inline std::string name(int result) {
    switch (result) {
        case kNoHostMemory: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case kNoCardMemory: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case kNotStarted: return "VK_ERROR_INITIALIZATION_FAILED";
        case kLost: return "VK_ERROR_DEVICE_LOST";
        case kNoExtension: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case kNoFeature: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case kNoDriver: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        default: return "VkResult " + std::to_string(result);
    }
}

// Whether the same question can get another answer in a moment: the driver
// listed no card without a word why (kOk), had no memory, could not set itself
// up (which the loader passes on as "no driver"), or its card is being reset.
inline constexpr bool may_pass(int result) {
    return result == kOk || result == kNoHostMemory || result == kNoCardMemory || result == kNotStarted || result == kLost ||
           result == kNoDriver;
}

// The kind of device a start would run on, as choose_device (gpu.cpp) ranks
// them.
inline constexpr int kNone = -1, kOther = 0, kSoftware = 1, kVirtual = 2, kIntegrated = 3, kCard = 4;

// What one look at the driver's list brought.
struct Look {
    bool installed = true;           // a Vulkan driver is installed
    bool started = true;             // and it started: an instance could be made
    int result = kOk;                // what it said
    int kind = kNone;                // the device the start would run on
    bool named = false;              // which the player named, or its driver
    std::string card;                // its name
    std::vector<std::string> unfit;  // "name: what it lacks", each card listed that the game can't run on
};

inline constexpr double kLongest = 10.0;  // seconds of looking again in all
inline constexpr double kPause = 0.5;     // between two looks

enum class Next { kTake, kAgain, kEnd };

// One start's looks: what kind of card it is, before there is a window; then
// the card itself, and its start. The time is for all of them together: with
// none found by the first, the second doesn't wait again.
class Search {
public:
    // What to do after a look at `now` (seconds on any clock). `window`: the
    // start is for one to play in - a software renderer draws a frame or two a
    // second, so there it is as good as none.
    Next next(const Look& l, double now, bool window) {
        const bool less = l.kind < best_, seen = best_ > kSoftware;
        best_ = std::max(best_, l.kind);
        if (l.kind != kNone && (l.named || (!less && l.kind != kSoftware))) {
            started();
            return Next::kTake;
        }
        // A card too old stays too old; one that was there a moment ago comes back.
        if (l.installed && (seen || l.unfit.empty()) && again(now, l.result)) return Next::kAgain;
        return l.kind != kNone && (l.kind != kSoftware || !window) ? Next::kTake : Next::kEnd;
    }
    // Something the driver could not do for the moment: whether to ask again
    // kPause later.
    bool again(double now, int result) {
        if (!may_pass(result)) return false;
        if (!asking_) since_ = now;
        asking_ = true;
        return now + kPause - since_ <= kLongest;
    }
    // It could: a failure after this has the whole time again.
    void started() { asking_ = false; }
    bool asking() const { return asking_; }

private:
    double since_ = 0;
    bool asking_ = false;
    int best_ = kNone;
};

// Where the start ended.
enum class Step {
    kNoDriver,  // no Vulkan driver is installed
    kDriver,    // the driver did not start
    kCards,     // it lists no card
    kSoftware,  // only a software renderer
    kUnfit,     // only cards the game can't run on
    kDevice,    // the card could not be started
    kSetup,     // it was, and could not give what the game is drawn with
    kWindow,    // it has no picture for the window
};

struct Failure {
    Step step = Step::kDriver;
    int result = kOk;                // what the driver said (kOk: nothing)
    std::string card;                // kSoftware, kDevice, kSetup: its name
    std::string detail;              // kWindow: what failed
    std::vector<std::string> unfit;  // kUnfit: the cards (Look)
};

// Why a look that ended the search did.
inline Failure failure(const Look& l) {
    const Step step = !l.installed           ? Step::kNoDriver
                      : !l.started           ? Step::kDriver
                      : !l.unfit.empty()     ? Step::kUnfit
                      : l.kind == kSoftware  ? Step::kSoftware
                                             : Step::kCards;
    return {step, l.result, l.card, {}, l.unfit};
}

// The player's text: what is wrong, then what to do about it.
inline std::string told(const Failure& f) {
    const std::string said = f.result == kOk ? std::string() : " (" + name(f.result) + ")";
    const std::string card = f.card.empty() ? "the graphics card" : "the " + f.card;
    const std::string full =
        "This can happen while another program uses all of the card's memory. Close other games and programs that use the graphics "
        "card, then start bbhost again. If that doesn't help, restart the computer. If the message still comes back, install the "
        "current driver for your graphics card.";
    const std::string driver = "Install the current driver for your graphics card, then start bbhost again.";
    const std::string& help = may_pass(f.result) ? full : driver;
    switch (f.step) {
        case Step::kNoDriver:
            return "bbhost draws the game with Vulkan, and this computer has no Vulkan driver.\n\n" + driver;
        case Step::kDriver:
            return "The graphics driver did not start" + said + ", so bbhost cannot draw the game.\n\n" + help;
        case Step::kCards:
            return "The graphics driver lists no graphics card" + said + ", so bbhost cannot draw the game.\n\n" + help;
        case Step::kSoftware:
            return "The graphics driver lists no graphics card, only " + (f.card.empty() ? std::string("a software renderer") : f.card) +
                   ", which draws on the processor and is far too slow for this game.\n\n" + help;
        case Step::kUnfit: {
            std::string text = "bbhost needs a graphics card with Vulkan 1.3.\n\nThis computer has:\n";
            for (const std::string& c : f.unfit) text += "- " + c + "\n";
            return text + "\nInstall the card's current driver, then start bbhost again. If the message comes back, the card is too old for bbhost.";
        }
        case Step::kDevice:
            return "The graphics driver could not start " + card + said + ", so bbhost cannot draw the game.\n\n" + help;
        case Step::kSetup:
            return "The graphics driver could not set up " + card + " for the game" + said + ".\n\n" + help;
        case Step::kWindow:
            return "The graphics driver has no picture for bbhost's window" + (f.detail.empty() ? std::string() : " (" + f.detail + ")") + ".\n\n" +
                   driver;
    }
    return {};
}

// Its first sentence, for a line of its own (the setup window's Shaders tab).
inline std::string brief(const std::string& text) {
    std::string s = text.substr(0, text.find("\n\n"));
    while (!s.empty() && (s.back() == '.' || s.back() == ':')) s.pop_back();
    return s;
}

}  // namespace gpu_search
