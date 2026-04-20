CUDA_VISIBLE_DEVICES=1 conda run -n DAv3 python script/train.py \
  --data_root '/home/yl366/temp_dataset/processed_dataset_merged/' \
  --epochs 100 \
  --batch_size 1 \
  --max_frames 10 \
  --min_frames 10 \
  --lr 5e-5 \
  --w_mask 1.0 \
  --w_normal 10.0 \
  --w_physics 0.0 \
  --w_divergence 0.0 \
  --num_workers 2 \
  --use_gt_camera \
  --debug_subset 20 \
  --save_every_epochs 50 \
  2>&1 | tee logs/debug_da3.log
