# HANDOFF

작성: 2026-11-30, `main` = `fde94a9`(v0.4.1 머지) 기준. 이 문서는 작업을 이어받는 사람을 위한 진행 상황 메모입니다.
저장소에서 계속 지킬 규칙(커밋 작성자, PR 방식, 검증 명령 등)은 [AGENTS.md](AGENTS.md)에, 릴리스 절차는
[RELEASING.md](RELEASING.md)에 있습니다. 먼저 AGENTS.md를 읽으세요.

**용어와 작업 방식**
- **관리자**: 저장소 소유자 JonPark0. 작업을 맡기는 사람입니다.
- 작업하는 쪽은 브랜치를 push하고 PR을 엽니다. 리뷰·머지, 태그 push, 릴리스 실행, 원격 브랜치 삭제, 저장소 설정은
  관리자가 합니다.
- 이전 클라우드 작업 세션에서 GitHub에 대해 할 수 있었던 일:
  - 할 수 있었던 것: 브랜치 push, REST API로 PR 열기, Actions 결과 조회
  - 막혀 있던 것: PR 머지, force push, 태그 push, Release API, 위키 저장소 push, GraphQL
- 관리자와는 한국어로 소통합니다. 진행 보고는 짧게, 근거 수치와 함께 합니다. 장시간 실험 중에는 1시간마다 상태
  (끝난 런 수, 디스크)를 점검했습니다.

## 1. 목표

**contilab**: PyTorch 기반 지속 학습(continual learning) 실증 연구 프레임워크입니다.

- 비전(MLP, 축소 ResNet-18)과 언어 모델(Hugging Face 인과 LM + 분류 헤드)에서 지속 학습 방법을 같은 조건으로
  비교합니다.
  - 지속 학습 방법 11종: Naive, Joint, EWC, LwF, ER, ER-ACE, DER++, A-GEM, GEM, LoRA-per-task, O-LoRA
  - 학습 후 통합(consolidation) 5종: Task Arithmetic, TIES, MagMax, 다중 교사 증류, 교사→학생 연속 증류
- 지표 30여 종(망각, BWT, stability gap, recency bias, 표현·가소성 지표 등)을 학습 후 저장된 원시 로그에서 계산합니다.
  통계는 부트스트랩 CI, 정확 Wilcoxon, Friedman/Nemenyi입니다.
- 시드 여러 개를 `torch.func.vmap` 앙상블로 함께 학습해 CPU에서도 연구 규모 실험을 끝냅니다. 설정 프로파일만 바꾸면
  GPU 규모로 확장됩니다.
- 공개물:
  - 저장소: https://github.com/JonPark0/contilab
  - 문서 사이트: https://jonpark0.github.io/contilab/ (GitHub Pages, `main`의 `docs/`)
  - 위키: `docs/wiki/`에서 자동 동기화
  - HF 데이터셋: https://huggingface.co/datasets/jonpark0/contilab-cpu-study
  - Zenodo concept DOI: `10.5281/zenodo.23906803`

**완료 기준**(설계 문서 `docs/design/2026-10-22-contilab-design.md` §1.5와 Results 페이지의 "Success criteria"):

1. smoke 프로파일에서 모든 방법과 통합 경로가 60초 안에 끝나고, 테스트가 모두 통과한다. → 충족
2. CPU 프로파일 실험 매트릭스가 끝나고 보고서가 만들어진다. → 충족(`cpu_main` 432런 모두 done)
3. Split MNIST Class-IL에서 Naive < {EWC, LwF} < {ER, DER++} < Joint 순서가 나온다. → 부분 충족(EWC는 Naive와 같음.
   Results 페이지에 근거 있음)
4. `contilab bench`가 vmap·compile 속도 향상을 보고한다. → 충족
5. 동등성·일관성 테스트(vmap 멤버 = 단독 실행, compile = eager 등)가 통과한다. → 충족
6. 추가 목표:
   - `gpu` 프로파일을 실제 GPU에서 검증 → **미완**(GPU 없음, CPU에서 가능한 범위만 검증)
   - PyPI 배포 → **미완**(관리자 설정 필요)

## 2. 현재 상태

### 끝난 것
- [x] 릴리스 v0.2.0(10-31), v0.3.0(11-02), v0.3.1(11-03), v0.4.0(11-09), v0.4.1(11-30)
  - GitHub 릴리스에 wheel과 sdist가 첨부돼 있고, 버전별 Zenodo DOI는 릴리스 노트에 있습니다.
  - v0.4.0 DOI: `10.5281/zenodo.24079990`, v0.4.1 DOI: `10.5281/zenodo.24671200`
- [x] CPU 연구(4코어 CPU)와 결과 공개
  - 결과는 `docs/wiki/Results.md`, 런별 CSV는 `docs/assets/results/data/`와 HF 데이터셋에 있습니다.

  | 실험 | 설정 | 런 수 |
  |---|---|---|
  | 본 연구(16종 × 6 벤치마크, MNIST 3종은 6시드, 나머지 3시드) | `cpu_main.yaml` + `cpu_main_seeds.yaml` | 432 |
  | 검증 정확도 기반 튜닝 비교 | `cpu_tuned.yaml` | 456 |
  | 작은 학생 모델 증류 | `cpu_student.yaml` | 12 |
  | text5 설계 규모(2,000/500) | `cpu_text5_full.yaml` | 36 |
  | GEM margin 0 ablation | `cpu_gem_margin.yaml` | 12 |

- [x] 주요 결과
  - 평균 순위: Joint 1.0, DER++ 3.3, ER-ACE 3.5, GEM 4.2(Friedman p = 1.5·10⁻⁸, CD 9.42)
  - 벤치마크별 1위(Joint 제외): Split MNIST Class-IL은 GEM 0.882, 두 CIFAR는 ER-ACE
  - MagMax는 저장 샘플 없이 모든 Class-IL·Domain-IL 벤치마크에서 Naive보다 높은 유일한 방법입니다.
- [x] 새 방법 4종(GEM, ER-ACE, O-LoRA, MagMax): 코드, 테스트, 문서, 결과
- [x] EWC 발산 수정
  - SGD에서 Fisher를 `max_stiffness/(lr·λ)`로 clamp합니다.
  - 비전 기본 λ는 30(튜닝 선택값)입니다.
- [x] `gpu` 프로파일을 CPU에서 점검(v0.4.1)
  - 비전 프리셋의 연속 평가 간격 ρ를 20으로, text5는 시드 하나씩 돌게 했습니다.
  - 고친 버그: LoRA 컴파일 그래프 한도, LoRA 합성곱의 vmap+bf16 dtype 오류, 따옴표 없는 `compile: off`
- [x] 문서 사이트, 위키, `llms.txt`, 구조화 데이터, IndexNow, HF 데이터셋 자동 재발행, Zenodo DOI 워크플로
- [x] 인수인계 정리(이 커밋)
  - Results 표·쌍체 검정·그림을 만드는 스크립트를 저장소로 옮겼습니다(`scripts/results_*.py`, `scripts/paired_tests.py`).
  - 로컬 사이트 검사 `scripts/check_site.py`를 추가했습니다.
  - Results 페이지 표가 CSV와 맞는지 확인하는 테스트 `tests/test_results_tables.py`를 추가했습니다.
  - 지속 규칙은 AGENTS.md에 정리했습니다.

### 진행 중인 것
- [ ] 이 인수인계 브랜치 `chore/handoff`의 PR 머지(관리자)

### 남은 것
- [ ] PyPI 배포(관리자 설정 필요, §6의 1번)
- [ ] `gpu` 프로파일을 실제 GPU에서 검증(§6의 2번)
- [ ] 머지된 원격 브랜치 정리(관리자)
  - 대상: `ci/pr-footer`, `docs/site-discoverability`, `docs/zenodo-doi`, `perf/compile-recompiles`, `release/0.3.0`,
    `release/0.3.1`
  - 모두 `main`에 포함된 것을 확인했습니다. `chore/handoff`도 머지 후 지우면 됩니다.
- [ ] Google Search Console 사이트맵 재제출(관리자, 11-05 기준 미해결이었으며 이후 처리 여부는 확인 필요)
  - 제출된 항목이 `/sitemap.xml`, 즉 `https://jonpark0.github.io/sitemap.xml`(루트, 404)로 보였습니다.
  - 지우고 입력란에 `sitemap.xml`만 넣어 다시 제출하면 됩니다. 실제 사이트맵은
    `https://jonpark0.github.io/contilab/sitemap.xml`에 있고 정상입니다.
- [ ] 저장소 소셜 미리보기 이미지 업로드(관리자: Settings → General → Social preview, `docs/assets/social-preview.png`)
- [ ] (선택) 옛 작성자 이름의 커밋 이력 재작성
  - 초기 커밋 26개(10-22–10-23)는 작성자 이름이 `Yeochoon, Park`입니다(같은 이메일). 이후 커밋은 `JonPark0`입니다.
  - 이름을 통일하려면 이력을 재작성하고 force push해야 하므로 관리자가 결정합니다.
  - PR 머지 커밋의 `Yeo Choon, Park`는 관리자의 GitHub 계정 이름이라 그대로 둡니다.
- [ ] (선택) HF 데이터셋 [discussion #1](https://huggingface.co/datasets/jonpark0/contilab-cpu-study/discussions/1)
  닫기. parquet 변환 봇의 알림이고, 조치할 것은 없습니다.

## 3. 주요 결정과 이유

| 결정 | 이유 |
|---|---|
| 시드를 `vmap` 앙상블로 함께 학습(`contilab/engine/ensemble.py`). ResNet은 GroupNorm | MLP에서 8시드 처리량이 1시드의 3.8배입니다. BatchNorm은 vmap과 running stats가 맞지 않습니다. |
| `cpu` 프로파일: CIFAR 2 epoch, text5 태스크당 1,000/200, CIFAR는 compile 없이 bf16, CIFAR·text5는 시드 하나씩(`max_E: 1`) | 4코어 CPU 예산 때문입니다. ResNet은 vmap 이득이 없고, compile은 정상 상태에서 이득이 없는데 그래프당 약 50초가 걸립니다. |
| EWC: 비전 λ = 30, SGD에서 Fisher clamp | λ = 100은 Permuted MNIST·CIFAR에서 모든 시드가 발산했습니다. 원인은 SGD 한 스텝이 앵커와의 거리를 (1 − lr·λ·F)배 하는데 누적 Fisher가 계속 커져 lr·λ·F > 2가 되는 것입니다. |
| 증류 기본값: TIES 병합 초기화, routed 타깃, 10 epoch | v0.1 기본값(θ₀, entropy, 1 epoch)은 학습이 부족했습니다(Split MNIST 0.223 → 0.871). |
| GEM | A-GEM과 같은 메모리·참조 배치를 쓰고, 과거 태스크별로 참조 기울기를 따로 구합니다(`Strategy.ref_groups`). 이중 QP는 K ≤ 10이면 자유 변수 집합을 모두 풀어 정확히 구하고, margin 0.5는 원 코드 값입니다. ablation(`cpu_gem_margin`) 결과, Class-IL 이득의 절반은 margin(재생처럼 작동)에서 나옵니다. |
| MagMax | 전문가를 순차로 미세조정하고, λ는 TA·TIES처럼 검증 정확도로 고릅니다(논문은 0.5 고정). |
| O-LoRA | 분류 헤드는 공유하고 계속 학습합니다. λ₁ = 0.5, AdamW lr 1e-3(원 코드 값)입니다. |
| run id = 해석된 설정 전체의 해시 | 기본값이 바뀌면 이전 런을 잘못 재사용하지 않기 위해서입니다. 대신 공개된 run id를 지키려면 설정에 옛 값을 고정합니다(`cpu_tuned.yaml`). |
| 결과 CSV는 추가만 하고 기존 행은 바이트 그대로 둠 | 공개 데이터와 비교할 수 있게 하기 위해서입니다. pandas로 다시 쓰면 모든 줄이 바뀝니다. |
| `gpu` 프로파일: 비전 ρ = 20, text5 `max_E: 1` | windowed forgetting의 창(태스크의 10 %)이 Split MNIST 약 34스텝, CIFAR-100 약 42스텝이라 ρ = 50이면 정의되지 않습니다. Qwen2.5-1.5B는 AdamW 상태까지 멤버 하나에 약 25 GB입니다. |
| 문서 사이트는 Just the Docs(remote theme), Pages는 `main`의 `/docs` | 설치할 것 없이 GitHub Pages 기본 빌더로 빌드됩니다. |
| 위키는 `wiki-sync.yml`, 릴리스는 `release.yml`로 처리 | 작업 세션에서는 위키 push와 Release API가 막혀 있었습니다. |

**시도했다가 버린 방법**
- Hugging Face Xet CDN으로 MNIST·CIFAR 받기: 403이 나서 원본 미러로 바꿨습니다(MNIST는 GCS, CIFAR는 fast.ai S3).
- CPU에서 ResNet을 `torch.compile`: 이득이 없어 껐습니다.
- EWC λ = 100: 발산해서 λ = 30과 clamp로 바꿨습니다.
- v0.1 증류 기본값: 학습이 부족해서 튜닝한 값으로 바꿨습니다.
- 새 방법을 넣고 `cpu_main.yaml`을 그대로 실행: 옛 런 111개를 다시 돌리게 됩니다. 옛 런의 설정에 v0.1 통합 기본값이
  저장돼 run id가 다르기 때문입니다(결과에는 영향 없음). 그래서 `"matrix.method.name=[...]"`로 새 방법만 실행했습니다.
- 모든 프로파일에서 ρ = 50: windowed forgetting이 정의되지 않는 벤치마크가 있었습니다.
- 로컬 사이트 빌드에서 remote theme을 내려받기: codeload.github.com이 막혀 테마 gem을 쓰는 방식으로 바꿨습니다.
- `download.pytorch.org`의 CPU 전용 torch: 프록시에 막혀 PyPI의 torch를 씁니다.

## 4. 파일 지도

### 패키지 `contilab/`
| 경로 | 역할 |
|---|---|
| `core/config.py` | 설정 데이터클래스(`RunConfig`, `EngineConfig` 등). `EngineConfig`는 compile 값을 검증합니다. |
| `core/scenario.py`, `core/types.py` | Task·Class·Domain-IL 로짓 마스크, `Batch`·`Stream` 타입 |
| `data/` | 벤치마크 다운로드·캐시(`download.py`, `cache.py`), 비전(`vision.py`), text5(`text.py`), 합성 스트림, 배칭 |
| `models/` | MLP, 축소 ResNet-18(GroupNorm), HF 분류기(`hf.py`), 자체 LoRA(`lora.py`: `LoRALinear`, `LoRAConv2d`) |
| `engine/` | vmap 앙상블(`ensemble.py`), 학습 스텝·compile(`step.py`), 학습 루프(`trainer.py`), 평가, 옵티마이저, 장치·정밀도 |
| `strategies/` | 지속 학습 방법(`naive`, `ewc`, `lwf`, `er`(ER, ER-ACE), `derpp`, `agem`, `gem`, `lora_per_task`, `olora`), 재생 버퍼 |
| `consolidate/` | 전문가 학습·캐시(`experts.py`), 병합(TA, TIES, MagMax: `merge.py`, `consolidator.py`), 증류, 헤드 조립 |
| `metrics/` | 원시 로그 수집기와 30여 지표, 통계(`stats.py`) |
| `report/` | 표(`tables.py`), 그림(`figures.py`), 보고서(`render.py`) |
| `runner/` | CLI(`cli.py`), 설정 로드·확장·run id(`config.py`), 실행(`execute.py`), 스케줄러, 마무리, 저장, bench |

### 설정 `configs/`
- `profiles/{smoke,cpu,gpu}.yaml`: 벤치마크·모델·엔진 기본값
- `experiments/*.yaml`: 실험 매트릭스(본문 §2의 표)

### 스크립트 `scripts/`
| 경로 | 역할 |
|---|---|
| `sync_docs.py` | 홈 차트 SVG와 변경 이력 페이지 생성(`--check`는 CI가 실행) |
| `hf_dataset.py` | HF 데이터셋 카드 생성·업로드 |
| `release_notes.py` | CHANGELOG에서 릴리스 노트 생성 |
| `sync_wiki.sh` | 위키 동기화(워크플로가 실행) |
| `results_tables.py` (신규) | Results 페이지의 개요·벤치마크별·순위 표 |
| `paired_tests.py` (신규) | Results 페이지의 쌍체 Wilcoxon 표 |
| `results_figures.py` (신규) | CD 다이어그램과 Split MNIST 그림(런 디렉터리 필요) |
| `check_site.py`, `site/Gemfile` (신규) | GitHub Pages gem으로 로컬 사이트 빌드와 링크·JSON-LD 검사 |

### 워크플로 `.github/workflows/`
| 파일 | 하는 일 |
|---|---|
| `tests.yml` | pytest, Python 3.11·3.13 |
| `docs.yml` | `sync_docs --check`와 Jekyll 빌드 |
| `release.yml` | 태그 `vX.Y.Z` 또는 수동 실행 → GitHub 릴리스, PyPI(변수로 꺼 둠), Zenodo DOI를 노트에 추가 |
| `hf-dataset.yml` | CSV가 바뀌면 HF 데이터셋 재발행 |
| `wiki-sync.yml` | `docs/wiki/` → GitHub 위키 |
| `indexnow.yml` | Pages 빌드 후 바뀐 페이지를 검색엔진에 알림 |
| `pr-footer.yml` | PR 본문의 도구 꼬리말 제거 |
| `zenodo-doi.yml` | 릴리스 노트에 DOI 추가 |

보조 스크립트는 `.github/scripts/`에 있습니다.

### 문서 `docs/`
- `index.md`, `ko/index.md`: 영어·한국어 홈
- `wiki/*.md`: 사이트와 위키 본문. 결과는 `wiki/Results.md`
- `assets/results/`: 그림과 `data/*.csv`
- `design/`: 설계 문서와 구현 계획
- `_config.yml`, `_includes/`: 테마 설정과 메타데이터
- `llms.txt`, `404.md`

### 이번 인수인계 커밋에서 바뀐 파일
| 파일 | 변경 |
|---|---|
| `HANDOFF.md` | 다시 작성 |
| `AGENTS.md` | 신규. 지속 규칙 |
| `scripts/results_tables.py`, `scripts/paired_tests.py`, `scripts/results_figures.py` | 신규. 이전에는 작업 공간에만 있던 도구를 정리해서 옮겼습니다. |
| `scripts/check_site.py`, `scripts/site/Gemfile` | 신규 |
| `tests/test_results_tables.py` | 신규 |
| `docs/wiki/Results.md` | 성공 기준의 테스트 수 갱신 |

최근 기능 변경의 내역은 `CHANGELOG.md`와 PR #18–#25를 보세요.

## 5. 알려진 문제, 막힌 부분, 미해결 질문

- **실제 GPU 미검증**
  - `gpu` 프로파일은 설정 해석과 CPU 축소 실행(비전 4종 × 10방법 × 3시드)까지만 확인했습니다.
  - text5의 Qwen2.5-1.5B 학습(메모리, 속도)은 확인하지 못했습니다.
- **CPU 연구의 측정 한계**(Results 페이지 Limitations에 적혀 있음)
  - text5 태스크는 57스텝이라 연속 평가 지점이 태스크당 2–3개입니다.
  - windowed forgetting은 text5와 Split CIFAR-100에서 정의되지 않습니다.
  - 미해결 질문: `cpu` 프로파일에서 text5의 ρ를 낮춰 다시 돌릴지. 돌리면 run id가 바뀌어 text5 런 전체를 다시
    돌려야 합니다.
- **결과 그림을 다시 만들 수 없음**
  - Results 페이지 그림은 런 디렉터리(`runs/`, 원시 로그)가 있어야 다시 만들 수 있는데, 그 디렉터리는 남아 있지
    않습니다.
  - 표와 쌍체 검정은 CSV만으로 다시 만들 수 있습니다.
  - 그림을 바꾸려면 해당 실험을 다시 돌려야 합니다(`cpu_main` 약 30시간).
- **CI가 docs 변경 때 테스트를 건너뜀**: `tests.yml`이 `docs/**`, `*.md` 변경을 무시하므로, CSV나 Results 페이지만
  바꾸면 CI 테스트가 돌지 않습니다. `pytest tests/test_results_tables.py`를 로컬에서 돌리세요.
- **GitHub Actions 사용량 한도**: 계정의 Actions 분이 소진되면 CI가 멈추고, 한도가 풀리면 다시 돕니다. 그동안은
  AGENTS.md의 "Checks before a pull request" 표대로 로컬에서 검증합니다.
- **작업 환경**
  - 컨테이너가 다시 만들어지면 `runs/`, `~/.cache/contilab`, 가상환경, git 사용자 설정이 사라집니다.
  - 프록시가 `download.pytorch.org`, `codeload.github.com`, `arxiv.org`를 막았습니다.
  - `jonpark0.github.io`는 네트워크 허용 목록에 `*.github.io`를 추가한 뒤 접근할 수 있었습니다.
- **PyPI에 패키지 없음**: `pypi.org/project/contilab`이 404입니다. 설정이 끝나기 전까지 설치는 릴리스 wheel이나 소스로 합니다.

## 6. 다음에 바로 할 작업

1. **PyPI 배포**(관리자 설정 → 재실행)
   - 설정은 `RELEASING.md`의 "PyPI"를 따릅니다.
     1. https://pypi.org/manage/account/publishing/ 에 pending publisher를 등록합니다. 프로젝트 `contilab`, owner
        `JonPark0`, repo `contilab`, workflow `release.yml`, environment `pypi`입니다.
     2. 저장소 Settings → Environments에서 `pypi`를 만듭니다.
     3. 저장소 Settings → Variables에 `PUBLISH_PYPI` = `true`를 넣습니다.
   - 그다음 Actions → Release → Run workflow에서 tag를 `v0.4.1`로 실행합니다. 기존 릴리스의 자산을 교체하고
     PyPI job이 0.4.1을 올립니다.
   - 확인: `pip install contilab==0.4.1`
2. **GPU 검증**(CUDA GPU 1대. 추정치로, text5의 1.5B 모델은 AdamW 상태를 포함해 멤버 하나에 약 25 GB가 들고,
   EWC·LwF는 Fisher·앵커·교사 사본으로 더 필요하므로 48 GB 이상을 권장)
   1. 설정을 만들고 비전부터 짧게 돌립니다.
      ```bash
      sed "s|^name: cpu_main|name: gpu_main|; s|^profile: cpu|profile: $PWD/configs/profiles/gpu.yaml|" \
        configs/experiments/cpu_main.yaml > /tmp/gpu_main.yaml
      contilab bench                                   # vmap·compile·bf16 처리량
      contilab run /tmp/gpu_main.yaml --root runs "matrix.preset=[split_mnist_class,split_cifar10_class]" \
        "matrix.method.name=[naive,er,gem,lora_per_task,olora,consolidate:magmax]" "matrix.seed=[0,1,2]"
      ```
      `profile:`이 이름이면 실험 파일 기준 `../profiles/`에서 찾으므로, 저장소 밖에 둔 설정에는 절대 경로를 넣습니다.
   2. 확인할 것:
      - 각 런의 `env.json`에서 `compile.used: true`이고, `vmap_fallback`·`memory_split`이 없어야 합니다.
      - `results.csv`에 `windowed_forgetting` 값이 있어야 합니다.
      - `TORCH_LOGS=recompiles`로 recompile 한도 경고가 없어야 합니다.
   3. 그다음 `"matrix.preset=[text5_class]" "matrix.method.name=[naive]" "matrix.seed=[0]"`로 text5 1.5B 한 런의
      메모리와 시간을 잽니다.
   4. 문제가 있으면 고치고 테스트를 추가합니다. 결과를 공개하려면 실험 설정을 `configs/experiments/`에 추가합니다.
3. **이 PR 머지 후 정리**: 원격 브랜치를 지우고(§2), Search Console 사이트맵을 재제출합니다. 그 뒤 이 문서의
   "진행 중인 것"과 "남은 것"을 갱신합니다.

## 7. 실행·테스트

```bash
git clone https://github.com/JonPark0/contilab && cd contilab
git config user.name JonPark0 && git config user.email yeochoony@gmail.com
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'

# 테스트(현재 225 통과, 5 skip = 네트워크 테스트)
CONTILAB_SMOKE_BUDGET_S=300 .venv/bin/pytest tests -q
.venv/bin/pytest tests -q --run-network          # 다운로드가 필요한 테스트 포함

# 모든 방법을 합성 스트림으로(4코어 1분 이내), 보고서
.venv/bin/contilab run configs/experiments/smoke_all.yaml && .venv/bin/contilab report runs/smoke_all

# 본 연구(4코어 약 30시간, 재개 가능) — 장시간 실행은 분리해서
setsid nohup .venv/bin/contilab run configs/experiments/cpu_main.yaml > cpu_main.log 2>&1 &
.venv/bin/contilab run configs/experiments/cpu_main_seeds.yaml   # MNIST 시드 3–5, 같은 디렉터리

# 문서·릴리스 검사
python3 scripts/sync_docs.py --check
python3 scripts/check_site.py
.venv/bin/python -m pip install build && .venv/bin/python -m build
python3 scripts/release_notes.py 0.4.1

# Results 페이지 표 다시 만들기
.venv/bin/python scripts/results_tables.py docs/assets/results/data/cpu_main.csv
.venv/bin/python scripts/paired_tests.py docs/assets/results/data/cpu_main.csv
```

## 8. 환경 재구성

- **도구**
  - Python 3.13(기본 `python3`), Python 3.11(CI 행렬, `/usr/bin/python3.11`), `uv`
  - Ruby 3.3과 Bundler(사이트 검사용), `git`, `gh` CLI
- **설치 명령**
  ```bash
  python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
  uv venv -p python3.11 .venv311 && VIRTUAL_ENV=.venv311 uv pip install -e '.[dev]'
  .venv/bin/pip install build
  python3 scripts/check_site.py     # 첫 실행에 github-pages, just-the-docs 0.12.0 gem을 설치
  ```
  - 이번 검증 때 설치된 버전은 torch 2.15.0, pandas 3.1.1, numpy 2.5.5입니다.
  - 0.4.0 연구 실행 때는 torch 2.14.1이었습니다.
- **환경 변수**(이름만 적습니다)

  | 이름 | 용도 |
  |---|---|
  | `CONTILAB_CACHE` | 데이터·전문가 캐시 위치, 선택 |
  | `CONTILAB_SMOKE_BUDGET_S` | smoke 테스트 시간 예산, 선택 |
  | `BUNDLE_PATH` | 사이트 gem 위치, 선택 |
  | `TORCH_LOGS` | 디버그용, 선택 |
  | `HF_TOKEN` | **비밀 값**. HF 업로드용이며, 보통은 GitHub 저장소 secret으로만 씁니다. |
  | `GITHUB_TOKEN` / `GH_TOKEN` | **비밀 값**. `gh`·API용이며, 세션의 GitHub 연동이 제공합니다. |
- **GitHub 저장소 설정**(저장소에 있어야 하는 것)
  - Actions secret `HF_TOKEN`: HF 쓰기 토큰. 있음
  - Actions variable `PUBLISH_PYPI`: 아직 없음
  - Environment `pypi`: 아직 없음
  - Pages: `main` / `docs`
  - Zenodo GitHub 연동: JonPark0 계정에서 켜져 있음
- **네트워크**(클라우드 작업 환경 허용 목록)
  - 패키지 저장소(PyPI, RubyGems)
  - `github.com`, `api.github.com`
  - `huggingface.co`(및 리다이렉트되는 CDN 호스트): text5·모델·데이터셋 확인
  - `storage.googleapis.com`(MNIST), `s3.amazonaws.com`(CIFAR)
  - `jonpark0.github.io`: 배포된 사이트 확인. 이전 환경에서는 `*.github.io`를 추가했습니다.
- **사용한 연동(커넥터)**
  - GitHub 연동: `JonPark0/contilab` 읽기·push. GraphQL이 막혀 PR은 REST `gh api`로 열었습니다.
  - Hugging Face 커넥터: `jonpark0` 계정으로 Hub 읽기(데이터셋·discussion 확인)
  - 세션 예약 알림: 장시간 실험 중 시간마다 점검할 때 썼습니다.
  - 이 중 비밀 값을 직접 넣은 것은 없습니다.

## 9. 잔여 파일(`handoff-extras.zip`)

- `git status --ignored` 기준으로 저장소에 커밋되지 않은 파일은 아래뿐이었습니다. 모두 다시 만들 수 있으니
  ZIP에서 뺐습니다.
  - 가상환경 `.venv/`, `.venv311/`
  - 빌드 결과 `contilab.egg-info/`
  - 캐시 `__pycache__/`
- 작업에 필요한데 저장소 밖(임시 작업 공간)에만 있던 도구는 이번 커밋으로 저장소에 넣었습니다.
  - Results 표·쌍체 검정·그림 스크립트
  - 사이트 빌드 Gemfile과 검사 스크립트
- 실험 런 디렉터리(`runs/`)와 데이터 캐시는 이 작업 공간에 남아 있지 않습니다. 결과는 CSV로 커밋돼 있습니다.
- 따라서 ZIP에는 `MANIFEST.txt`만 들어 있고, 복원할 파일은 없습니다. MANIFEST에 위 내용이 그대로 적혀 있습니다.
- 비밀 값이 든 파일은 없었습니다.
