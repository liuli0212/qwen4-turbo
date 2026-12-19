// clang++ -std=c++20 tests/tool_draft.cpp -o /tmp/tool-draft && /tmp/tool-draft
#include "../src/tool_draft.hpp"
#include <cassert>

int main() {
    constexpr int begin = 248058, end = 248059, eos = 248046;
    const std::vector<int> history = {
        11, begin, 1, 2, 3, 4, 5, 6, 7, 8, 9, end, eos, 21,
        begin, 1, 2, 3, 4, 5, 6, 7, 8, 10, end, eos, 22
    };
    std::vector<int> draft(7, -1);
    q4t::ToolDraft lookup(history);
    std::vector<int> output = {begin};
    assert(lookup.propose(output, draft, 8) == 7);
    assert((draft == std::vector<int>{1, 2, 3, 4, 5, 6, 7}));
    output.insert(output.end(), {1, 2, 3, 4, 5, 6, 7, 8});
    assert(lookup.propose(output, draft, 2) == 1 && draft[0] == 10);
    assert(lookup.propose(output, draft, 8) == 3 && draft[2] == eos);
    output.push_back(42);  // target rejected the old argument
    assert(lookup.propose(output, draft, 8) == 2 && draft[0] == end);
    output.push_back(end);
    assert(lookup.propose(output, draft, 8) == 0);

    q4t::ToolDraft changed(history);
    assert(changed.propose({begin}, draft, 8) == 7);
    assert(changed.propose({begin, 1234}, draft, 8) == 0);
    assert(q4t::ToolDraft(history).propose({begin}, draft, 1) == 0);
    assert(q4t::ToolDraft(history).propose({99}, draft, 8) == 0);
    const std::vector<int> incomplete = {begin, 1, 2, 3};
    assert(q4t::ToolDraft(incomplete).propose({begin}, draft, 8) == 0);
    std::vector<int> distant = history;
    distant.resize(40000);
    assert(q4t::ToolDraft(distant).propose({begin}, draft, 8) == 0);
}
