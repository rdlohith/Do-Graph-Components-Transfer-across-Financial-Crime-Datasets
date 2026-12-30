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
for d in HI-Small LI-Small; do for i in full recent all; do python boost.py $d $i --device cuda; done; done
for d in TabFormer Elliptic; do python boost.py $d recent --device cuda; done
# parts of the summary of recent transactions, with the parameters of the whole one
for p in sender receiver content timing; do python boost.py TabFormer recent --exp parts --part $p --tag @$p --seeds 7 17 27 --device cuda; done
for p in sender receiver; do python boost.py HI-Small recent --exp parts --part $p --tag @$p --seeds 7 17 27 --device cuda; done

# deep tabular and history models
for d in HI-Small LI-Small; do for m in tabm_both tabm_patterns hist hist_patterns; do python deep.py $d $m; done; done
for m in tabm_attr tabm_both hist; do python deep.py TabFormer $m; done
for m in tabm_both tabm_agg hist; do python deep.py Elliptic $m; done
python deep.py Control hist --default --seeds 7 17 27

# the ladder with the summary of recent transactions
for d in HI-Small LI-Small TabFormer Elliptic; do
  python graph_recent.py $d
  python graph_recent.py $d --models gat_struct magat vgat --seeds 7 17 27 37 47
done

# transaction-level GNN, daily graph, deliberate leak, equal tuning
for d in HI-Small LI-Small; do python txgnn.py $d; python daily.py $d; done
python daily_cards.py
python daily_cards.py --frozen
python leak.py
for d in HI-Small LI-Small TabFormer Elliptic; do python tune.py $d; done

# repeated runs with the same seeds
python train.py recheck Elliptic --models gat gat_struct magat magat_reach vgat mlp --seeds 7 17
python train.py recheck TabFormer --models gat gat_struct magat magat_reach --seeds 7 17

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
  for f in attr both recent; do python boost.py roll$i $f --exp rolling_boost --seeds $S --device cuda --least 1000; done
  python deep.py roll$i hist --seeds $S
done
# the same windows and the main split without the chip and swipe indicators
for d in TabFormer roll0 roll1 roll2 roll3 roll4; do
  python train.py nochip $d --models $CORE --tag @nochip --drop 2 4 --seeds $S
  python deep.py $d hist --drop 2 4 --tag @nochip --seeds $S
  for f in attr both recent; do python boost.py $d $f --exp nochip --drop 2 4 --tag @nochip --seeds $S --device cuda --least 1000; done
done

# unlabelled later transactions planted in the control
F="--models mlp sage gat vgat --seeds 7 17 27"
python future.py
python train.py future Control $F --graph all --profiles all --tag @all
for w in future1_train future1_all future0.1_all future0.01_all; do python train.py future Control $F --graph $w --profiles $w --tag @$w; done

# depth and normalisation
python train.py ablation HI-Small --models gat --tag @d1 --cfg '{"depth":1}'
python train.py ablation HI-Small --models gat --tag @d3 --cfg '{"depth":3}'
python train.py ablation HI-Small --models magat --tag @raw --profiles rawstruct

# gated models on TabFormer at each other's tuned configurations
for m in gat_struct magat vgat; do
  cfg=$(python -c "import json; print(json.dumps(json.load(open('../results/neural_params.json'))['TabFormer/$m']['params']))")
  python train.py crossed TabFormer --models $(echo gat_struct magat vgat | tr ' ' '\n' | grep -vx $m) --tag @${m}_settings --cfg "$cfg"
done

# stopping rule and skip connection
G="gat gat_struct magat vgat"
python train.py stall TabFormer --models mlp $G --tag @p40 --cfg '{"patience":40}'
python train.py stall TabFormer --models $G --tag @noskip --cfg '{"skip":false}'
python train.py stall TabFormer --models mlp $G --tag @epoch --cfg '{"batch":32768,"neg":10,"patience":42,"eval_every":7}'

# no later transaction in the recent histories
for d in HI-Small LI-Small TabFormer Elliptic; do python test_future.py $d 500; done

# statistics, tables and figures
python analyse.py
python analyse_more.py trans trans_gates rolling nochip gap leak tuned crossed ablation gates transfer added known_entities daily_cards future stall graph_recent recent_parts address_history fraud_runs
python cost.py
python make_results.py
python make_figures.py
