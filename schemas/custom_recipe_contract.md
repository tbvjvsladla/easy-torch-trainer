# 커스텀 레시피 슬롯 계약 (`custom_recipe`)

워커에 전용 선택 스킬이 없는 신규 논문·특수 모델·고객사 커스텀 학습을 상위 오케스트레이터가 위임할 때 사용하는 계약이다.

## 필수 전달 항목

1. `repo_url` + `commit_sha`: 재현 가능한 소스 고정 커밋.
2. `entry_command`: CPU `--validate-only` 프리플라이트 명령 및 본 실행 명령.
3. `config_path` + `overrides`: 실행 YAML 및 CLI dotlist.
4. `checkpoint_dir` + `resume_flag`: 중단·재개 경로 규약.
5. `success_metrics`: First-step health 기준 및 종료 게이트 지표(예: 유한 loss, peak VRAM, tokens/s, 평가 점수).

## 워커의 책임 경계

- 워커는 커스텀 모델의 알고리즘 자체를 임의로 재설계하지 않고, **공통 스킬(`pytorch-train-core`, `training-observe-recover`)**만으로 프리플라이트 → First-step health → 평면 1 자율 보정(OOM/I/O/NaN 복구) → 원자 체크포인트 → 메트릭 회수를 보장한다.
- 자주 반복되는 커스텀 레시피는 추후 사용자 승인으로 워커의 선택 스킬(`skill-activation.yaml`)로 승격할 수 있다.
