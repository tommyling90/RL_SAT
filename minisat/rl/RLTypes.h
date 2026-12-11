//
// Created by Tommy Ling on 2026-11-17.
//

#ifndef RLTYPES_H
#define RLTYPES_H

#include <cstddef>
#include <cstring>

namespace Minisat {
namespace RL {

enum class State {
    ShallowLowLBD = 0,
    ShallowHighLBD,
    DeepLowLBD,
    DeepHighLBD,
    Count
};

enum class Action {
    FirstUIP = 0,
    LastUIP,
    AllUIP,     // First-UIP clause, then all-UIP reduction (Feng & Bacchus, SAT 2020)
    Count
};

constexpr std::size_t StateCount =
    static_cast<std::size_t>(State::Count);

constexpr std::size_t ActionCount =
    static_cast<std::size_t>(Action::Count);

// Reward given after each cut choice (all rewards are costs, i.e. <= 0).
//  Conflict : -1 when the next conflict happens, 0 when the instance is solved
//             (original formulation: total return = -number of conflicts).
//  LBD      : -LBD of the clause learnt with the chosen cut (immediate, local
//             quality signal that depends on the action).
//  Backjump : -1 + (decision level - backtrack level) / decision level, in [-1, 0):
//             a conflict costs less when the learnt clause backjumps far.
enum class RewardMode {
    Conflict = 0,
    LBD,
    Backjump
};

inline bool parseRewardMode(const char* name, RewardMode& out) {
    if (std::strcmp(name, "conflict") == 0) { out = RewardMode::Conflict; return true; }
    if (std::strcmp(name, "lbd") == 0)      { out = RewardMode::LBD;      return true; }
    if (std::strcmp(name, "backjump") == 0) { out = RewardMode::Backjump; return true; }
    return false;
}

struct AgentConfig {
    double alpha = 0.0; // learning rate; 0 means 1/(n+1) (sample average, decays to 0)
    double gamma = 0.9; // discount factor
    double epsilon = 0.1; // exploration
    unsigned int seed = 42;
    bool training = true;
    int actions = 2;    // actions the agent may choose: 2 = {First, Last}, 3 = {First, Last, All}
};

    // TODO: les seuils à tester et choisir
inline State makeState(int depth, int lastLBD, int depthThreshold = 10, int lbdThreshold = 5) {
    const bool deep = depth > depthThreshold;
    const bool highLBD = lastLBD > lbdThreshold;

    return static_cast<State> (
        (deep ? 2 : 0) + (highLBD ? 1 : 0));
}
}
}

#endif //RLTYPES_H
