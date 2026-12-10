// Stage 1: the original node/link based back-propagation network,
// driven from the command line instead of the MFC dialog.
//
// It reproduces the training loop of the former OScopeThread::Run():
//   repeat until every pattern is within the tolerance (or max epochs):
//     for each pattern: Set_Value -> Run -> Set_Error -> Learn
// The error curve that used to be drawn by the oscilloscope control is
// written to a CSV file instead (--log).

#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

#include "nn/args.h"
#include "nn_classic/EpochBP.h"
#include "nn_classic/GenBP.h"
#include "nn_classic/GenSteepness.h"

namespace {

void PrintUsage() {
    std::cout <<
        "usage: classic_train [options]\n"
        "  --data FILE        pattern file (id in... out...)   [data/iris.dat]\n"
        "  --layers L0,..,Ln  nodes per layer (input..output)  [4,5,3]\n"
        "  --lr X             learning rate                    [0.45]\n"
        "  --momentum X       momentum term                    [0.9]\n"
        "  --tolerance X      |output-target| < tol is 'good'  [0.5]\n"
        "  --algo epoch|online|steepness  batch (Epoch_BP_Link), per-pattern (BP_Link), or a\n"
        "                     sigmoid with a learnable steepness per node (Steepness.h) [epoch]\n"
        "  --beta X           initial steepness for --algo steepness [1.0]\n"
        "  --target-acc X     stop when this fraction is good  [1.0]\n"
        "  --max-epochs N     stop after N epochs              [20000]\n"
        "  --print-every N    console print interval           [500]\n"
        "  --save FILE        save best network                [classic.net]\n"
        "  --log FILE         CSV log of epoch,error,good      [classic_log.csv]\n"
        "  --seed N           random seed                      [time]\n";
}

template <class NET>
int Train(NET& net, std::vector<std::unique_ptr<Pattern>>& data, const nn::Args& args,
          int n_out, bool epoch_mode) {
    const double tol = args.d("tolerance", 0.5);
    const long max_epochs = args.i("max-epochs", 20000);
    const int print_every = args.i("print-every", 500);
    const std::string save_path = args.str("save", "classic.net");
    std::ofstream log(args.str("log", "classic_log.csv"));
    log << "epoch,error,good\n";

    const int n = static_cast<int>(data.size());
    // Stop (and succeed) once this many patterns are within the tolerance.
    const int need = static_cast<int>(std::ceil(args.d("target-acc", 1.0) * n));
    int best = 0, good = 0;
    long epoch = 0;
    double total_error = 0.0;
    while (good < need && epoch < max_epochs) {
        good = 0;
        total_error = 0.0;
        // Epoch_BP_Link applies the accumulated weight change here
        // (divided by the number of patterns); BP_Link ignores it.
        if (epoch_mode) net.Epoch(n);
        for (auto& p : data) {
            net.Set_Value(p.get());
            net.Run();
            net.Set_Error(p.get());
            net.Learn();
            int good_outputs = 0;
            for (int j = 0; j < n_out; ++j) {
                if (std::fabs(net.Get_Value(j) - p->Out(j)) < tol) ++good_outputs;
                total_error += std::fabs(net.Get_Error(j));
            }
            if (good_outputs == n_out) ++good;
        }
        total_error /= n;
        log << epoch << "," << total_error << "," << good << "\n";
        if (good > best) {
            best = good;
            std::ofstream out(save_path);
            net.Save(out);
        }
        if (print_every > 0 && epoch % print_every == 0) {
            std::cout << "epoch " << epoch << "  error " << total_error
                      << "  good " << good << "/" << n << "\n";
        }
        ++epoch;
    }
    std::cout << "finished after " << epoch << " epochs: error " << total_error
              << ", good " << good << "/" << n << " (best " << best << ")\n";
    std::ofstream out(save_path);
    net.Save(out);
    return good >= need ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    nn::Args args(argc, argv);
    if (args.has("help")) {
        PrintUsage();
        return 0;
    }
    std::srand(args.has("seed") ? static_cast<unsigned>(args.i("seed", 0))
                                : static_cast<unsigned>(std::time(nullptr)));

    std::vector<int> layers = args.ints("layers", {4, 5, 3});
    if (layers.size() < 2) {
        std::cerr << "--layers needs at least input and output sizes\n";
        return 2;
    }
    const int n_in = layers.front();
    const int n_out = layers.back();

    const std::string data_path = args.str("data", "data/iris.dat");
    std::ifstream infile(data_path);
    if (!infile) {
        std::cerr << "cannot open " << data_path << "\n";
        return 2;
    }
    std::vector<std::unique_ptr<Pattern>> data;
    while (infile >> std::ws, infile.good() && infile.peek() != EOF) {
        data.emplace_back(new Pattern(n_in, n_out, infile));
        if (infile.fail()) {
            data.pop_back();
            break;
        }
    }
    std::cout << "loaded " << data.size() << " patterns from " << data_path << "\n";
    if (data.empty()) return 2;

    const double lr = args.d("lr", 0.45);
    const double mt = args.d("momentum", 0.9);
    const std::string algo = args.str("algo", "epoch");
    int n_layers = static_cast<int>(layers.size());

    if (algo == "online") {
        Generic_BackProp<Input_Node, BP_Hidden_Node, BP_Output_Node, BP_Link> net(
            lr, mt, n_layers, layers.data());
        return Train(net, data, args, n_out, false);
    }
    if (algo == "epoch") {
        Generic_BackProp<Input_Node, BP_Hidden_Node, BP_Output_Node, Epoch_BP_Link> net(
            lr, mt, n_layers, layers.data());
        return Train(net, data, args, n_out, true);
    }
    if (algo == "steepness") {
        // Sigmoid with a learnable steepness beta per node (Steepness.h),
        // epoch-averaged updates for both the weights and beta.
        Generic_Steepness<Input_Node, Steepness_Hidden_Node, Steepness_Output_Node, Epoch_BP_Link> net(
            lr, mt, args.d("beta", 1.0), n_layers, layers.data());
        const int rc = Train(net, data, args, n_out, true);
        std::cout << "learned steepness of the output nodes:";
        for (int j = 0; j < n_out; ++j) std::cout << " " << net.Get_Beta(n_layers - 1, j);
        std::cout << "\n";
        return rc;
    }
    std::cerr << "unknown --algo " << algo << "\n";
    return 2;
}
