---
name: specforge-torchspec
description: "[선택 스킬] SGLang SpecForge 또는 TorchSpec(Ray + Mooncake)으로 대규모 장문 온라인 스트리밍 추측 디코딩(DFlash/DFlash2/MTP/EAGLE3)을 학습할 때 온디맨드로 로드한다."
---

# SpecForge & TorchSpec 온라인 스트리밍 학습 (`specforge-torchspec`)

> 이 스킬은 `skill-activation.yaml`에 등록된 **선택 특화 스킬**이다(전역 심볼릭 링크 금지).

## 프레임워크 선택 기준

| 프레임워크 | 최적 용도 | 핵심 강점 |
|---|---|---|
| **SGLang SpecForge** | DFlash2 `strict` 선택기, D-PACE/TV/CE 통제 Ablation, 멀티-GPU 온라인 분산 학습 | `Qwen3.8-27B`급 온라인 분산 레시피, `unary_topK_recall`·`greedy_prefix_survival` 정밀 진단 지표 |
| **TorchSpec** | 16K~64K 장문 Reasoning 온라인 스트리밍(디스크 0 TB), Disaggregated 캡처/트레이너 분리 | Mooncake 메모리 버퍼, Final Hidden State 기반 Teacher Logits 재구성(VRAM/전송 23× 절감), `--validate-only` 프리플라이트 |

## 필수 가드레일

- 경로 선택기 miss 정책은 `replace` 대신 **`strict`(마스크 처리)**를 기본으로 한다.
- On-Policy 텍스트 코퍼스(JSONL)는 Reasoning ON / OFF를 층화(Stratified)해 수집·평가한다.
- BF16 학습 드래프터를 FP16으로 서빙하면 오버플로로 수락률 0% 붕괴가 발생할 수 있으므로 서빙 검증 시 BF16 dtype을 강제한다.
- 이종 GPU 간 WAN/Tailscale 동기 분산 학습(DDP) 및 원격 Hidden-State 스트리밍은 금지한다(단일 고속 노드 내부에서만 실행).
