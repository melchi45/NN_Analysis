// Stage 2/3: tensor-based MLP trained on the classic pattern files.
//
// Default settings reproduce the classic network (sigmoid units, MSE error,
// full-batch SGD with lr 0.45 and momentum 0.9 as in Epoch_BP_Link). Stage 3 options switch to
// what language models use: softmax + cross-entropy and AdamW.

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "nn/args.h"
#include "nn/data/pattern_dataset.h"
#include "nn/loss.h"
#include "nn/models/mlp.h"
#include "nn/optim.h"

using namespace nn;

namespace {

void PrintUsage() {
    std::cout <<
        "usage: mlp_train [options]\n"
        "  --data FILE          pattern file                      [data/iris.dat]\n"
        "  --layers L0,..,Ln    layer sizes                       [4,5,3]\n"
        "  --act NAME           hidden activation sigmoid|tanh|relu|gelu [sigmoid]\n"
        "  --loss mse|ce        MSE on sigmoid outputs, or softmax cross-entropy [mse]\n"
        "  --optim sgd|adamw    optimizer                         [sgd]\n"
        "  --lr X               learning rate                     [0.45 sgd, 0.01 adamw]\n"
        "  --momentum X         SGD momentum                      [0.9]\n"
        "  --weight-decay X     weight decay                      [0]\n"
        "  --batch N            mini-batch size (0 = full batch)  [0]\n"
        "  --epochs N           training epochs                   [300]\n"
        "  --standardize        z-score the inputs\n"
        "  --target-acc X       exit code 0 only if accuracy >= X [0]\n"
        "  --log FILE           CSV log epoch,loss,accuracy       [mlp_log.csv]\n"
        "  --seed N             random seed                       [1]\n";
}

int Argmax(const Tensor& t, int row) {
    int best = 0;
    for (int c = 1; c < t.cols(); ++c)
        if (t.at(row, c) > t.at(row, best)) best = c;
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help")) {
        PrintUsage();
        return 0;
    }
    const std::vector<int> sizes = args.ints("layers", {4, 5, 3});
    const std::string loss_name = args.str("loss", "mse");
    const std::string optim_name = args.str("optim", "sgd");
    const int epochs = args.i("epochs", 300);
    int batch = args.i("batch", 0);  // 0 = whole data set, like Epoch_BP_Link
    Rng rng(static_cast<uint64_t>(args.i("seed", 1)));

    PatternDataset ds;
    try {
        ds = PatternDataset::load(args.str("data", "data/iris.dat"), sizes.front(), sizes.back());
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
    if (args.has("standardize")) ds.standardize();
    if (batch <= 0) batch = ds.size();
    std::cout << "patterns " << ds.size() << ", inputs " << ds.n_in() << ", outputs " << ds.n_out()
              << "\n";

    if (loss_name != "mse" && loss_name != "ce") {
        std::cerr << "unknown --loss " << loss_name << "\n";
        return 2;
    }
    const bool use_ce = loss_name == "ce";
    // MSE trains sigmoid outputs towards the one-hot targets (classic);
    // cross-entropy works on raw logits and applies softmax inside the loss.
    auto net = make_mlp(sizes, args.str("act", "sigmoid"), use_ce ? "none" : "sigmoid", rng);
    std::cout << "parameters " << net->num_parameters() << "\n";

    std::unique_ptr<Optimizer> opt;
    if (optim_name == "sgd") {
        opt.reset(new SGD(net->parameters(), static_cast<real>(args.d("lr", 0.45)),
                          static_cast<real>(args.d("momentum", 0.9)),
                          static_cast<real>(args.d("weight-decay", 0.0))));
    } else if (optim_name == "adamw") {
        opt.reset(new AdamW(net->parameters(), static_cast<real>(args.d("lr", 0.01)), real(0.9),
                            real(0.999), real(1e-8), static_cast<real>(args.d("weight-decay", 0.0))));
    } else {
        std::cerr << "unknown --optim " << optim_name << "\n";
        return 2;
    }

    MSELoss mse;
    SoftmaxCrossEntropy ce;
    std::ofstream log(args.str("log", "mlp_log.csv"));
    log << "epoch,loss,accuracy\n";
    Tensor xb, yb;
    std::vector<int> lb;
    double acc = 0;
    for (int ep = 0; ep < epochs; ++ep) {
        std::vector<int> idx = shuffled_indices(ds.size(), rng);
        double loss_sum = 0;
        int correct = 0;
        for (int b = 0; b < ds.size(); b += batch) {
            const int e = std::min(ds.size(), b + batch);
            ds.gather(idx, b, e, xb, yb, lb);
            opt->zero_grad();
            Tensor out = net->forward(xb);
            if (use_ce) {
                loss_sum += ce.forward(out, lb) * (e - b);
                net->backward(ce.backward());
            } else {
                loss_sum += mse.forward(out, yb) * (e - b);
                net->backward(mse.backward());
            }
            opt->step();
            for (int r = 0; r < out.rows(); ++r)
                if (Argmax(out, r) == lb[static_cast<size_t>(r)]) ++correct;
        }
        acc = static_cast<double>(correct) / ds.size();
        log << ep << "," << loss_sum / ds.size() << "," << acc << "\n";
        if (ep % 50 == 0 || ep == epochs - 1) {
            std::printf("epoch %4d  loss %.5f  train-acc %.3f\n", ep, loss_sum / ds.size(), acc);
        }
    }

    // Final accuracy with the trained weights (no update)
    Tensor out = net->forward(ds.X);
    int correct = 0;
    for (int r = 0; r < out.rows(); ++r)
        if (Argmax(out, r) == ds.label[static_cast<size_t>(r)]) ++correct;
    acc = static_cast<double>(correct) / ds.size();
    std::printf("final accuracy %.4f (%d/%d)\n", acc, correct, ds.size());
    return acc >= args.d("target-acc", 0.0) ? 0 : 1;
}
