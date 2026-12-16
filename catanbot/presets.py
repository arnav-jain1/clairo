"""Clairo's original plan-and-reply settings, shared by the UI and Immunity."""

V53_SEARCH = (
    "pig,samples=64,reply_plans=8,finalists=6,reply_beam=12,depth=10,"
    "reply_leaf_k=2,reply_leaf_gap=0.05,"
    "ply2_plans=3,ply2_keep_all=1,ply2_depth=3,ply2_beam=4,ply2_topk=3,"
    "ply2_gap=0.08,ply2_min_w=0.008,ply2_opp_k=2,ply2_opp_gap=0.05,ply2_opp_min_w=0.08,"
    "guess=0,threads=4"
)
V53_FAST_SEARCH = (
    "pig,samples=32,reply_plans=8,finalists=6,reply_beam=12,depth=10,"
    "reply_leaf_k=2,reply_leaf_gap=0.05,"
    "ply2_plans=3,ply2_keep_all=1,ply2_depth=3,ply2_beam=4,ply2_topk=3,"
    "ply2_gap=0.08,ply2_min_w=0.008,ply2_opp_k=2,ply2_opp_gap=0.05,ply2_opp_min_w=0.08,"
    "guess=0,threads=4"
)
