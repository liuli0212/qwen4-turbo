#pragma once

namespace q4t::tok {

inline constexpr int eos             = 248044; // <|endoftext|>
inline constexpr int im_start        = 248045; // <|im_start|>
inline constexpr int im_end          = 248046; // <|im_end|>
inline constexpr int vision_start    = 248053; // <|vision_start|>
inline constexpr int vision_end      = 248054; // <|vision_end|>
inline constexpr int image_pad       = 248056; // <|image_pad|>
inline constexpr int tool_call_open  = 248058; // <tool_call>
inline constexpr int tool_call_close = 248059; // </tool_call>
inline constexpr int think_open      = 248068; // <think>
inline constexpr int think_close     = 248069; // </think>
inline constexpr int draft_mask      = 248077; // DFlash2 proposal mask token
inline constexpr int vocab_size      = 248320;

} // namespace q4t::tok
