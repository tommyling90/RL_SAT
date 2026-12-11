/*****************************************************************************************[Main.cc]
Copyright (c) 2003-2006, Niklas Een, Niklas Sorensson
Copyright (c) 2007-2010, Niklas Sorensson

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
**************************************************************************************************/

#include <errno.h>
#include <zlib.h>
#include <memory>
#include <chrono>

#include "minisat/utils/System.h"
#include "minisat/utils/ParseUtils.h"
#include "minisat/utils/Options.h"
#include "minisat/core/Dimacs.h"
#include "minisat/core/Solver.h"

using namespace Minisat;

//=================================================================================================


static Solver* solver;
// Terminate by notifying the solver and back out gracefully. This is mainly to have a test-case
// for this feature of the Solver as it may take longer than an immediate call to '_exit()'.
static void SIGINT_interrupt(int) { solver->interrupt(); }

// Note that '_exit()' rather than 'exit()' has to be used. The reason is that 'exit()' calls
// destructors and may cause deadlocks if a malloc/free function happens to be running (these
// functions are guarded by locks for multithreaded use).
static void SIGINT_exit(int) {
    printf("\n"); printf("*** INTERRUPTED ***\n");
    if (solver->verbosity > 0){
        solver->printStats();
        printf("\n"); printf("*** INTERRUPTED ***\n"); }
    _exit(1); }


//=================================================================================================
// Main:


int main(int argc, char** argv)
{
    try {
        setUsageHelp("USAGE: %s [options] <input-file> <result-output-file>\n\n  where input may be either in plain or gzipped DIMACS.\n");
        setX86FPUPrecision();

        // Extra options:
        //
        IntOption    verb   ("MAIN", "verb",   "Verbosity level (0=silent, 1=some, 2=more).", 1, IntRange(0, 2));
        IntOption    cpu_lim("MAIN", "cpu-lim","Limit on CPU time allowed in seconds.\n", 0, IntRange(0, INT32_MAX));
        IntOption    mem_lim("MAIN", "mem-lim","Limit on memory usage in megabytes.\n", 0, IntRange(0, INT32_MAX));
        BoolOption   strictp("MAIN", "strict", "Validate DIMACS header during parsing.", false);

        BoolOption rlEnabled(
            "RL", "rl", "Enable RL cut selection.", false);

        BoolOption rlTrain(
            "RL", "rl-train", "Enable exploration and updates.", false);

        DoubleOption rlAlpha(
            "RL", "rl-alpha", "Learning rate; 0 means 1/(n+1) per state-action.",
            0.0, DoubleRange(0, true, 1, true));

        StringOption rlReward(
            "RL", "rl-reward", "Step reward: conflict, lbd or backjump.", "conflict");

        DoubleOption rlGamma(
            "RL", "rl-gamma", "Discount factor.",
            0.9, DoubleRange(0, true, 1, false));

        DoubleOption rlEpsilon(
            "RL", "rl-epsilon", "Exploration probability.",
            0.1, DoubleRange(0, true, 1, true));

        IntOption rlActions(
            "RL", "rl-actions", "Actions for training: 2 = First/Last-UIP, 3 = + all-UIP.",
            2, IntRange(2, 3));

        IntOption rlSeed(
            "RL", "rl-seed", "Agent random seed.",
            42, IntRange(0, INT32_MAX));

        IntOption rlDepth(
            "RL", "rl-depth", "Shallow/deep threshold.",
            10, IntRange(0, INT32_MAX));

        IntOption rlLBD(
            "RL", "rl-lbd", "Low/high LBD threshold.",
            5, IntRange(0, INT32_MAX));

        IntOption rlBudget(
            "RL", "rl-budget", "Conflict budget; zero means unlimited.",
            0, IntRange(0, INT32_MAX));

        DoubleOption rlPenalty(
            "RL", "rl-penalty", "Terminal budget/interruption reward.", -10.0);

        StringOption rlInput(
            "RL", "rl-input", "Q-table to load.", "");

        StringOption rlOutput(
            "RL", "rl-output", "Training Q-table output.", "");

        StringOption traceFile(
            "RL",
            "trace-file",
            "Optional per-conflict CSV path.",
            "");
        parseOptions(argc, argv, true);

        RL::RewardMode rewardMode = RL::RewardMode::Conflict;
        if (!RL::parseRewardMode((const char*)rlReward, rewardMode)) {
            fprintf(stderr, "ERROR: Unknown -rl-reward: %s (use conflict, lbd or backjump).\n",
                    (const char*)rlReward);
            return 1;
        }

        std::unique_ptr<RL::QAgent> agent;
        if (rlEnabled) {
            if (!rlTrain && !((const char*)rlInput)[0]) {
                fprintf(stderr, "ERROR: RL evaluation requires -rl-input (Q-Table).\n");
                return 1;
            }

            if (rlTrain && !((const char*)rlOutput)[0]) {
                fprintf(stderr, "ERROR: RL training requires -rl-output to record Q-Table.\n");
                return 1;
            }

            RL::AgentConfig config;
            config.alpha = rlAlpha;
            config.gamma = rlGamma;
            config.epsilon = rlEpsilon;
            config.seed = rlSeed;
            config.training = rlTrain;
            config.actions = rlActions;

            agent.reset(new RL::QAgent(config));

            if (((const char*)rlInput)[0] && !agent->load((const char*)rlInput)) {
                fprintf(stderr, "ERROR: Cannot load Q-table (or its action count differs from -rl-actions): %s\n",
                        (const char*)rlInput);
                return 1;
            }
        }

        auto saveAgent = [&]() -> bool {
            if (agent && rlTrain && !agent->save((const char*)rlOutput))
            {
                fprintf(stderr, "ERROR: Cannot save Q-table: %s\n", (const char*)rlOutput);
                return false;
            }

            return true;
        };
        Solver S;

        S.setRLAgent(agent.get(), rlDepth, rlLBD, rlPenalty, rewardMode);
        if (rlBudget > 0)
            S.setConfBudget(rlBudget);

        auto closeTrace = [](FILE* file) { fclose(file); };
        std::unique_ptr<FILE, decltype(closeTrace)> trace(nullptr, closeTrace);

        if (((const char*)traceFile)[0]) {
            trace.reset(fopen((const char*)traceFile, "w"));

            if (!trace) {
                fprintf(stderr, "ERROR: Cannot open conflict trace.\n");
                return 1;
            }

            fprintf(
                trace.get(),
                "conflict,state,action,depth,previous_lbd,"
                "learnt_lbd,learnt_size,backtrack,reward\n");

            S.setConflictTrace(trace.get());
        }

        using Clock = std::chrono::steady_clock;
        Clock::time_point solveStart;
        double solveCPUStart = 0.0;

        auto reportEpisode = [&](lbool status) -> bool {
            const double seconds =
                std::chrono::duration<double>(
                    Clock::now() - solveStart).count();

            const double cpuSeconds = cpuTime() - solveCPUStart;

            if (trace &&
                (fflush(trace.get()) != 0 || ferror(trace.get())))
            {
                fprintf(stderr, "ERROR: Cannot write conflict trace.\n");
                return false;
            }

            const auto& e = S.episodeStats();

            printf(
                "c EXPERIMENT {\"status\":\"%s\","
                "\"conflicts\":%llu,\"decisions\":%llu,"
                "\"propagations\":%llu,\"solve_wall_seconds\":%.17g,"
                "\"solve_cpu_seconds\":%.17g,\"rl_enabled\":%s,"
                "\"total_reward\":%.17g,\"terminal_reward\":%.17g,"
                "\"has_terminal_reward\":%s,"
                "\"first_uip\":%llu,\"last_uip\":%llu,"
                "\"all_uip\":%llu,\"all_uip_removed\":%llu}\n",
                status == l_True ? "SAT"
                    : status == l_False ? "UNSAT" : "INDETERMINATE",
                (unsigned long long)S.conflicts,
                (unsigned long long)S.decisions,
                (unsigned long long)S.propagations,
                seconds,
                cpuSeconds,
                agent ? "true" : "false",
                e.total_reward,
                e.terminal_reward,
                e.has_terminal_reward ? "true" : "false",
                (unsigned long long)e.first_uip,
                (unsigned long long)e.last_uip,
                (unsigned long long)e.all_uip,
                (unsigned long long)e.all_uip_removed);

            return true;
        };

        double initial_time = cpuTime();

        S.verbosity = verb;
        
        solver = &S;
        // Use signal handlers that forcibly quit until the solver will be able to respond to
        // interrupts:
        sigTerm(SIGINT_exit);

        // Try to set resource limits:
        if (cpu_lim != 0) limitTime(cpu_lim);
        if (mem_lim != 0) limitMemory(mem_lim);
        
        if (argc == 1)
            printf("Reading from standard input... Use '--help' for help.\n");
        
        gzFile in = (argc == 1) ? gzdopen(0, "rb") : gzopen(argv[1], "rb");
        if (in == NULL)
            printf("ERROR! Could not open file: %s\n", argc == 1 ? "<stdin>" : argv[1]), exit(1);
        
        if (S.verbosity > 0){
            printf("============================[ Problem Statistics ]=============================\n");
            printf("|                                                                             |\n"); }
        
        parse_DIMACS(in, S, (bool)strictp);
        gzclose(in);
        FILE* res = (argc >= 3) ? fopen(argv[2], "wb") : NULL;
        
        if (S.verbosity > 0){
            printf("|  Number of variables:  %12d                                         |\n", S.nVars());
            printf("|  Number of clauses:    %12d                                         |\n", S.nClauses()); }
        
        double parsed_time = cpuTime();
        if (S.verbosity > 0){
            printf("|  Parse time:           %12.2f s                                       |\n", parsed_time - initial_time);
            printf("|                                                                             |\n"); }
 
        // Change to signal-handlers that will only notify the solver and allow it to terminate
        // voluntarily:
        sigTerm(SIGINT_interrupt);

        solveStart = Clock::now();
        solveCPUStart = cpuTime();

        if (!S.simplify()){
            if (res != NULL) fprintf(res, "UNSAT\n"), fclose(res);
            if (S.verbosity > 0){
                printf("===============================================================================\n");
                printf("Solved by unit propagation\n");
                S.printStats();
                printf("\n"); }
            printf("UNSATISFIABLE\n");
            if (!reportEpisode(l_False)) return 1;
            if (!saveAgent()) return 1;
            exit(20);
        }
        
        vec<Lit> dummy;
        lbool ret = S.solveLimited(dummy);
        if (!reportEpisode(ret)) return 1;
        if (!saveAgent()) return 1;
        if (S.verbosity > 0){
            S.printStats();
            printf("\n"); }
        printf(ret == l_True ? "SATISFIABLE\n" : ret == l_False ? "UNSATISFIABLE\n" : "INDETERMINATE\n");
        if (res != NULL){
            if (ret == l_True){
                fprintf(res, "SAT\n");
                for (int i = 0; i < S.nVars(); i++)
                    if (S.model[i] != l_Undef)
                        fprintf(res, "%s%s%d", (i==0)?"":" ", (S.model[i]==l_True)?"":"-", i+1);
                fprintf(res, " 0\n");
            }else if (ret == l_False)
                fprintf(res, "UNSAT\n");
            else
                fprintf(res, "INDET\n");
            fclose(res);
        }
        
#ifdef NDEBUG
        exit(ret == l_True ? 10 : ret == l_False ? 20 : 0);     // (faster than "return", which will invoke the destructor for 'Solver')
#else
        return (ret == l_True ? 10 : ret == l_False ? 20 : 0);
#endif
    } catch (OutOfMemoryException&){
        printf("===============================================================================\n");
        printf("INDETERMINATE\n");
        exit(0);
    }
}
