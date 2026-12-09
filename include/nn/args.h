// Minimal command-line argument parser shared by all apps.
//   --key value   or   --key=value   or   --flag
#pragma once

#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace nn {

class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a.rfind("--", 0) != 0) {
                positional_.push_back(a);
                continue;
            }
            a = a.substr(2);
            auto eq = a.find('=');
            if (eq != std::string::npos) {
                kv_[a.substr(0, eq)] = a.substr(eq + 1);
            } else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                kv_[a] = argv[++i];
            } else {
                kv_[a] = "1";
            }
        }
    }

    bool has(const std::string& k) const { return kv_.count(k) != 0; }

    std::string str(const std::string& k, const std::string& def) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? def : it->second;
    }
    int i(const std::string& k, int def) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? def : std::atoi(it->second.c_str());
    }
    double d(const std::string& k, double def) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? def : std::atof(it->second.c_str());
    }
    // Comma separated integer list, e.g. "4,5,3"
    std::vector<int> ints(const std::string& k, const std::vector<int>& def) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return def;
        std::vector<int> out;
        std::stringstream ss(it->second);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
        }
        return out;
    }
    const std::vector<std::string>& positional() const { return positional_; }

private:
    std::map<std::string, std::string> kv_;
    std::vector<std::string> positional_;
};

}  // namespace nn
