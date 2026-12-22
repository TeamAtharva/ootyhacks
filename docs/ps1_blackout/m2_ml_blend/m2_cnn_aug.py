"""M2 CNN augmentation test: reruns m2_cnn_blend (CAL01 LOCO, blend+CNN rank-avg) with dihedral flip/rotate augmentation and 3x steps.
Run by hand: cd app/ps1 && python ../../docs/ps1_blackout/m2_ml_blend/m2_cnn_aug.py > ../../docs/ps1_blackout/logs/cnn_aug.log. Called by nothing. Writes stdout only.
No duplicate: m2_cnn_blend.py is the un-augmented run; this only patches m2_cnn.train_predict. User said: "which one is the best option" -> augment CAL01.
"""
import functools, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "app", "ps1"))
import m2_cnn as C, m2_cnn_blend as CB
C.train_predict = functools.partial(C.train_predict, aug=True, steps=600)
CB.main()
