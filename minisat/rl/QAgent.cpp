//
// Created by Tommy Ling on 2026-11-17.
//

#include "minisat/rl/QAgent.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace Minisat {
namespace RL {

namespace {

std::size_t index(State state) {
    const auto i = static_cast<std::size_t>(state);
    assert(i < StateCount);
    return i;
}

std::size_t index(Action action)
{
    const auto i = static_cast<std::size_t>(action);
    assert(i < ActionCount);
    return i;
}
}

QAgent::QAgent(const AgentConfig& config)
    : config_(config),
    rng_(config.seed) {
    if (config.actions < 2 || config.actions > static_cast<int>(ActionCount) ||
        !(config.alpha >= 0.0 && config.alpha <= 1.0) ||
        !(config.gamma >= 0.0 && config.gamma < 1.0) ||
        !(config.epsilon >= 0.0 && config.epsilon <= 1.0)) {
        throw std::invalid_argument("invalid actions/alpha/gamma/epsilon!");
    }
}

Action QAgent::selectAction(State state) {
    const auto s = index(state);

    // epsilon
    if (config_.training) {
        std::uniform_real_distribution<double> probability(0.0, 1.0);

        if (probability(rng_) < config_.epsilon) {
            std::uniform_int_distribution<int> randomAction(
                0, config_.actions - 1);

            return static_cast<Action>(randomAction(rng_));
        }
    }

    const auto& row = q_[s];
    const double bestValue = bestQ(row);

    std::array<std::size_t, ActionCount> ties{};
    std::size_t tieCount = 0;

    for (std::size_t a = 0; a < static_cast<std::size_t>(config_.actions); ++a) {
        if (row[a] == bestValue) {
            ties[tieCount++] = a;
        }
    }

    if (config_.training && tieCount > 1) {
        std::uniform_int_distribution<int> randomTie(0, static_cast<int>(tieCount) - 1);

        return static_cast<Action>(ties[randomTie(rng_)]);
    }

    return static_cast<Action>(ties[0]);
}

void QAgent::update(State state, Action action, double reward, State nextState, bool terminal) {
    if (!config_.training)
        return;
    const auto s = index(state);
    const auto a = index(action);

    const auto i = ++updates_[s][a];
    // Constant alpha if given, otherwise the original decaying 1/(n+1).
    const double alpha = config_.alpha > 0.0
        ? config_.alpha
        : 1.0 / (static_cast<double>(i) + 1.0);

    double target = reward;

    if (!terminal) {
        const auto& nextRow = q_[index(nextState)];

        target += config_.gamma * bestQ(nextRow);
    }
    q_[s][a] += alpha * (target - q_[s][a]);
}

void QAgent::setTraining(bool training) {
    config_.training = training;
}

double QAgent::bestQ(const QRow& row) const {
    return *std::max_element(row.begin(), row.begin() + config_.actions);
}

int QAgent::actions() const {
    return config_.actions;
}

double QAgent::qValue(State state, Action action) const {
    return q_[index(state)][index(action)];
}

bool QAgent::save(const std::string& path) const {
    std::ofstream file(path);

    if (!file)
        return false;

    file << "RL_SAT_QTABLE_V1 "
         << StateCount << ' ' << config_.actions << '\n';

    file << std::setprecision(17);

    for (std::size_t s = 0; s < StateCount; ++s) {
        for (std::size_t a = 0; a < static_cast<std::size_t>(config_.actions); ++a)
            file << q_[s][a] << ' ' << updates_[s][a] << '\n';
    }

    file.close();
    return !file.fail();
}

bool QAgent::load(const std::string& path) {
    std::ifstream file(path);

    if (!file)
        return false;

    std::string version;
    std::size_t states = 0;
    std::size_t actions = 0;

    if (!(file >> version >> states >> actions) ||
        version != "RL_SAT_QTABLE_V1" ||
        states != StateCount ||
        actions < 2 || actions > ActionCount)
    {
        return false;
    }

    // Training must keep the action set of the table; a frozen agent adopts it.
    if (config_.training && actions != static_cast<std::size_t>(config_.actions))
        return false;

    QTable loadedQ{};
    CountTable loadedUpdates{};

    for (std::size_t s = 0; s < StateCount; ++s) {
        for (std::size_t a = 0; a < actions; ++a) {
            if (!(file >> loadedQ[s][a] >> loadedUpdates[s][a]) ||
                !std::isfinite(loadedQ[s][a]))
            {
                return false;
            }
        }
    }

    q_ = loadedQ;
    updates_ = loadedUpdates;
    config_.actions = static_cast<int>(actions);
    return true;
}

}
}