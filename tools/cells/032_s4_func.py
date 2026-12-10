def stage4(ctx):
    """Stage 4: trees and indexes - BST vs AVL, the B+ tree, and the segment tree of days."""
    trees = stage4_trees(ctx)
    bpt = stage4_bpt(ctx)
    seg = stage4_seg(ctx)
    ctx["trees"] = {"bst": trees, "bpt": bpt, "seg": seg}
    return ctx


ctx = stage4(ctx)
