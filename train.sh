CUDA_VISIBLE_DEVICES=1,2 nohup python script/train.py \
  --data_root '/rhf/yl366/Mirror3D/processed_dataset_merged/' \
  --epochs 200 \
  --batch_size 4 \
  --max_frames 40 \
  --min_frames 10 \
  --lr 5e-5 \
  --w_mask 0.1\
  --w_divergence 0.0\
  --w_physics 0.0 \
  --num_workers 4 \
  --w_normal 10.0 \
  --w_physics 2.0 \
  --w_divergence 2.0 \
  --use_gt_camera \
  --save_every_epochs 1 \
  --ckpt_to_load '/rhf/yl366/ckpts/MirrorNormal/first_convergence/epoch_005.pt' \
  > logs/run_gpu2_1.log 2>&1 &