"""The Event–Player graph arm, one implementation per video mode.

`oracle/` builds the graph from recorded event captions; `default/` compiles it from captions
generated from the frames. Both offer the same tools, and `representations.load` picks one by the
corpus's video mode.
"""
