//
// Created by Tommy Ling on 2026-11-17.
//

#ifndef QAGENT_H
#define QAGENT_H

#include <array>
#include <random>
#include <cstdint>
#include <string>

#include "minisat/rl/RLTypes.h"

namespace Minisat {
namespace RL {

class QAgent {
public:
    explicit QAgent(const AgentConfig& config = AgentConfig{});

    Action selectAction(State state);

    // update Q-table
    void update(State state, Action action, double reward, State nextState, bool terminal);

    void setTraining(bool training);

    // Q-table value lookup
    double qValue(State state, Action action) const;

    int actions() const;

    // sauvegarder Q-values et update counts pour entraîner davantage
    bool save(const std::string& path) const;
    bool load(const std::string& path);

private:
    using QRow = std::array<double, ActionCount>;
    using QTable = std::array<QRow, StateCount>;

    using CountRow = std::array<std::uint64_t, ActionCount>;
    using CountTable = std::array<CountRow, StateCount>;

    double bestQ(const QRow& row) const;   // max over the allowed actions

    AgentConfig config_;
    QTable q_{};
    CountTable updates_{};
    std::mt19937 rng_;
};

}
}
#endif //QAGENT_H
