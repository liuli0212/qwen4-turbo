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

    // Thinking mode: prompt ends with <think> (248068). Ignore everything
    // (including quoted <tool_call>) until </think> (248069), then match even
    // when DFlash2 emits <tool_call> plus initial body tokens in one batch,
    // and keep working across a second tool call in the same response.
    constexpr int think_open = 248068, think_close = 248069;
    std::vector<int> think_prompt = history;
    think_prompt.push_back(think_open);
    q4t::ToolDraft after_think(think_prompt);
    std::vector<int> think_out = {101, begin, 1, 2};
    assert(after_think.propose(think_out, draft, 8) == 0);
    think_out.insert(think_out.end(), {think_close, 500, begin, 1, 2});
    assert(after_think.propose(think_out, draft, 8) == 7);
    assert((draft == std::vector<int>{3, 4, 5, 6, 7, 8, 10}));
    think_out.insert(think_out.end(), {3, 4, 5, 6, 7, 8, 10, end});
    assert(after_think.propose(think_out, draft, 8) == 0);
    think_out.insert(think_out.end(), {501, begin});
    assert(after_think.propose(think_out, draft, 8) == 7);
    assert((draft == std::vector<int>{1, 2, 3, 4, 5, 6, 7}));

    // At every possible pause, replay everything already emitted. Quoted
    // tools inside reasoning, changed arguments, and a completed first call
    // must not pollute history or shift proposal alignment for a second call.
    const std::vector<int> stream = {
        88, begin, 77, 78, end, 99, think_close, 501,
        begin, 1, 2, 3, 4, 5, 6, 7, 8, 42, end, 502, begin, 1, 2, 3
    };
    for (size_t cut=1; cut<stream.size(); ++cut) {
        auto frame=think_prompt;
        frame.insert(frame.end(),stream.begin(),stream.begin()+cut);
        q4t::ToolDraft resumed(frame,int(think_prompt.size())), continuous(think_prompt);
        std::vector<int> full, suffix;
        for (size_t i=0; i<stream.size(); ++i) {
            full.push_back(stream[i]);
            std::vector<int> expected(7,-1), actual(7,-1);
            int n=continuous.propose(full,expected,8);
            if (i<cut) continue;
            suffix.push_back(stream[i]);
            assert(resumed.propose(suffix,actual,8)==n && actual==expected);
        }
    }
    // A call generated in this reply must not become its own lookup source.
    std::vector<int> frame={think_open,think_close,begin,1,2,end};
    q4t::ToolDraft no_history(frame,1);
    assert(no_history.propose({begin},draft,8)==0);
}
