#include "execution.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace nism::studio {
namespace {

ExecutionResult run_shell(const std::string& command) {
    ExecutionResult result;
    std::string output;
    const std::string wrapped = command + " 2>&1";
    FILE* pipe = popen(wrapped.c_str(), "r");
    if (!pipe) {
        result.output = "Nism: no se pudo iniciar el proceso\n";
        result.exit_code = -1;
        return result;
    }

    char buffer[512];
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) output += buffer;
    const int status = pclose(pipe);
    result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    result.success = result.exit_code == 0;
    result.output = std::move(output);
    return result;
}

std::string write_temp_source(const std::string& suffix, const std::string& source) {
    std::string pattern = "/tmp/nism-cell-XXXXXX";
    std::vector<char> path(pattern.begin(), pattern.end());
    path.push_back('\0');
    const int fd = mkstemp(path.data());
    if (fd < 0) return {};
    close(fd);
    const std::string path_string = path.data() + suffix;
    std::rename(path.data(), path_string.c_str());
    std::ofstream file(path_string);
    file << source;
    return file ? path_string : std::string{};
}

} // namespace

ExecutionResult execute_cell(Cell& cell) {
    cell.state = CellState::Running;
    ExecutionResult result;

    switch (cell.kind) {
        case CellKind::Markdown:
            result = {true, 0, cell.source};
            break;
        case CellKind::Terminal:
            result = run_shell(cell.source);
            break;
        case CellKind::Python: {
            const auto source = write_temp_source(".py", cell.source);
            result = source.empty() ? ExecutionResult{false, -1, "Nism: no se pudo crear el archivo Python\n"}
                                    : run_shell("python3 " + source);
            if (!source.empty()) std::remove(source.c_str());
            break;
        }
        case CellKind::Cpp: {
            const auto source = write_temp_source(".cpp", cell.source);
            const auto binary = source + ".out";
            result = source.empty() ? ExecutionResult{false, -1, "Nism: no se pudo crear el archivo C++\n"}
                                    : run_shell("g++ -std=c++20 -O2 " + source + " -o " + binary + " && " + binary);
            if (!source.empty()) {
                std::remove(source.c_str());
                std::remove(binary.c_str());
            }
            break;
        }
    }

    cell.state = result.success ? CellState::Finished : CellState::Failed;
    cell.output = result.output;
    return result;
}

} // namespace nism::studio
