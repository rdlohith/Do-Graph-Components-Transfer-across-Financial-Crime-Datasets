#!/bin/bash
# Every experiment, in order. Finished runs are skipped on a restart. One GPU with 8 GB is enough.
set -e
cd "$(dirname "$0")"

# datasets; not needed for the ones downloaded in prepared form
python aml_data.py HI-Small LI-Small
python build_d2_features.py
python bundles.py HI-Small LI-Small TabFormer Control Elliptic roll0 roll1 roll2 roll3 roll4
# subgraph patterns: patterns.py needs a Linux Python with snapml
python patterns_input.py HI-Small LI-Small
for d in HI-Small LI-Small; do python patterns.py ../cache/j45 $d; done

# main experiment
AML="mlp mlp_struct gcn gin sage sage_dir gat gat_struct magat magat_reach magat_aux vgat"
python train.py main TabFormer --models mlp mlp_struct gcn gin sage sage_dir gat gat_struct magat magat_reach magat_motif4 vgat
python train.py main Elliptic
for d in HI-Small LI-Small; do python train.py main $d --tail --models $AML; done
python train.py main Control

# boosting references
for d in HI-Small LI-Small Elliptic TabFormer Control; do
  for i in attr both; do python boost.py $d $i --default; done
done
for d in HI-Small LI-Small Elliptic TabFormer; do python boost.py $d both; done
for d in Elliptic TabFormer; do python boost.py $d attr; done
python boost.py Elliptic agg
for d in HI-Small LI-Small; do python boost.py $d patterns; done

# deep tabular and history models
for d in HI-Small LI-Small; do for m in tabm_both tabm_patterns hist hist_patterns; do python deep.py $d $m; done; done
for m in tabm_attr tabm_both hist; do python deep.py TabFormer $m; done
for m in tabm_both tabm_agg; do python deep.py Elliptic $m; done
python deep.py Control hist --default --seeds 7 17 27

# transaction-level GNN, daily graph, deliberate leak, equal tuning
for d in HI-Small LI-Small; do python txgnn.py $d; python daily.py $d; done
python leak.py
for d in HI-Small LI-Small TabFormer Elliptic; do python tune.py $d; done

# test-period information in the graph, in the profiles, or in both; rolling windows
CORE="mlp mlp_struct sage sage_dir gat gat_struct magat vgat"
S="7 17 27 37 47"
for d in HI-Small LI-Small TabFormer; do
  python train.py trans_all_all $d --graph all --profiles all --models $CORE --seeds $S
  python train.py trans_all_train $d --graph all --profiles train --models $CORE --seeds $S
  python train.py trans_train_all $d --graph train --profiles all --models $CORE --seeds $S
  python boost.py $d both --exp trans_boost_all --profiles all --default
  python boost.py $d both --exp trans_boost_all --profiles all --seeds $S
done
for i in 0 1 2 3 4; do
  python train.py rolling roll$i --models $CORE --seeds $S
  for f in attr both; do python boost.py roll$i $f --exp rolling_boost --seeds 7 17 27; done
done

# statistics
python analyse.py
python analyse_more.py trans rolling gap leak tuned ablation gates
