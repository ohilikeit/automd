# 1. Introduction

---

> 원문: [MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156) (NUS · MIT CSAIL · A*STAR · Liquid AI 외, 2026-05)

### 1. 배경 및 문제 제기

LLM은 학습이 끝난 뒤의 일을 모릅니다. 최신 정보나 사내 문서 같은 새 지식을 알려 주는 방법은 지금까지 세 가지였고, 저마다 약점이 있습니다.

| 방법 | 어떻게 하나 | 약점 |
|---|---|---|
| **검색해서 넣기** (RAG, ICL) | 관련 문서를 찾아 prompt에 붙임 | 엉뚱한 문서가 섞이면 답이 흔들림. 여러 문서에 흩어진 정보를 엮지 못함 |
| **LLM을 다시 학습** (fine-tuning) | 지식을 LLM의 weight에 직접 넣음 | 비싸고 기존 지식을 잊음. API로만 쓰는 모델에는 불가능 |
| **압축해서 넣기** (latent memory) | 문서를 soft token으로 압축 | 압축한 모델에서만 읽을 수 있어 다른 LLM으로 못 옮김 |

### 2. 제안: MeMo (Memory as a Model)

MeMo의 아이디어는 "**기억을 작은 모델 하나로 따로 만들자**"입니다.

- **Memory model**: 새 문서들을 학습한 작은 모델 (1.5B~14B)
- **Executive model**: 추론과 최종 답변을 맡는 큰 LLM. 전혀 건드리지 않습니다.

큰 모델은 문서를 검색하지 않습니다. 그 문서를 다 읽고 외운 **조수에게 물어봅니다.** 한 번이 아니라 여러 번, 질문을 잘게 나눠서 묻습니다.

![image_1](https://raw.githubusercontent.com/ohilikeit/automd/master/data/outputs/images/memory_as_a_model/image_1.png)

그림의 왼쪽이 학습, 오른쪽이 추론입니다.

- **왼쪽 (Training)**: Target Corpus가 Generator model을 거쳐 Q/A 아이콘으로 표시된 **Reflections**가 됩니다. Reflection은 문서에서 뽑아낸 질문-답 쌍입니다. 가운데 박스의 5단계가 이를 만드는 과정이고 완성된 QA로 Memory model을 학습시킵니다.
- **오른쪽 (Inference)**: 사용자가 "Who is Linda to Earl?"이라고 묻습니다. Executive model은 Memory model과 3개 stage(Grounding → Entity Identification → Answer Synthesis)에 걸쳐 질문과 답을 주고받은 뒤 "Linda is Earl's wife"라고 답합니다.
- 눈꽃 표시가 붙은 Generator model과 Executive model은 학습되지 않습니다. 학습되는 것은 Memory model뿐입니다.

→ **Memory model은 QA로 배우고, Executive model은 QA로 묻습니다. 배운 형식과 묻는 형식이 같다는 점이 MeMo의 핵심입니다.**

![image_2](https://raw.githubusercontent.com/ohilikeit/automd/master/data/outputs/images/memory_as_a_model/image_2.png)

표는 바람직한 성질 6개를 방법별로 체크한 것입니다. 기존 세 방법은 각각 2~3개 항목에서 ×를 받습니다. MeMo는 기억을 별도 모델로 떼어 냈기 때문에 6개를 모두 충족합니다. 큰 LLM은 그대로 두고, 검색 index가 필요 없고, API 모델에도 붙일 수 있고, 다른 LLM으로 옮길 수 있습니다.

### 3. 핵심 결과

- **긴 문서에서 검색 방식의 2배**: NarrativeQA에서 53.58%. 가장 좋은 검색 baseline은 26.62%입니다.
- **엉뚱한 문서가 섞여도 버팁니다**: RAG 계열은 5~6%p 떨어지고 MeMo는 2%p 안에서 유지됩니다.
- **큰 모델만 갈아 끼우면 됩니다**: Memory model은 그대로 두고 Executive model만 더 좋은 것으로 바꿔도 12~27%p 오릅니다.

# 2. 학습: 문서를 QA로 바꿔 외우게 하기

---

## 2.1 5단계 Data Synthesis Pipeline

문서 원문을 그대로 학습시키면 모델은 문장을 외울 뿐입니다. 사실들을 서로 엮지 못해 처음 보는 질문에는 약합니다. 그래서 Generator model이 문서를 5단계에 걸쳐 QA로 다시 씁니다.

| 단계 | 하는 일 | 만들어지는 QA |
|---|---|---|
| **1. Fact extraction** | 문서를 chunk로 나눠 사실을 뽑음 | 적혀 있는 사실 + 추론해야 아는 사실 |
| **2. Consolidation** | 같은 인물·시기·관계의 QA를 묶음 | 여러 사실을 한 번에 묻는 질문 |
| **3. Verification & rewriting** | 원문 없이도 이해되는지 검사 | "그들", "위 표에서" 같은 표현을 고치거나 버림 |
| **4. Entity surfacing** | 단서를 주고 이름을 맞히게 함 | "~를 발명하고 ~와 일한 사람은?" → 이름 |
| **5. Cross-document synthesis** | 관련 문서들을 묶어 문서 간 연결을 찾음 | 여러 문서를 봐야 답할 수 있는 질문 |

그중 두 단계는 왜 필요한지 알아 둘 만합니다.

- **Step 4**는 reversal curse 때문에 필요합니다. "A는 B이다"를 배운 모델은 "B는 누구인가?"에 답하지 못하곤 합니다. 그래서 **단서에서 이름으로 가는 방향**을 따로 가르칩니다. 이 능력은 추론의 Stage 2에서 쓰입니다.
- **Step 5**는 두 종류의 연결을 찾습니다.
  - **Converging clues**: 여러 문서의 단서를 합쳐야 누구인지 알 수 있는 경우
  - **Parallel properties**: 서로 다른 문서의 대상들이 같은 속성을 가져 비교할 수 있는 경우

이렇게 만든 QA는 데이터셋 하나당 66만~164만 개입니다.

## 2.2 Memory model 학습

만든 QA로 작은 모델을 fine-tuning합니다. 입력은 **질문뿐**이고 원문 문서는 주지 않습니다.

RAG에서는 모델이 주어진 문서에서 답을 찾아 옮기면 됩니다. Memory model은 볼 문서가 없으니 지식을 weight 안에 넣을 수밖에 없습니다.

→ **오픈북이 아니라 클로즈드북 시험으로 훈련시킵니다.**

## 2.3 새 문서가 오면: Model merging

문서가 추가될 때마다 처음부터 다시 학습하면 비용이 계속 불어납니다. 논문은 **model merging**을 대안으로 실험합니다.

1. 새 문서 묶음만으로 Memory model을 하나 더 학습합니다. 출발점은 기존과 같은 base model입니다.
2. 각 모델이 base에서 얼마나 달라졌는지(task vector)를 구합니다.
3. 그 변화량들을 합쳐 모델 하나로 만듭니다.

합친 뒤에도 Memory model은 하나이므로 추론 방식은 바뀌지 않습니다. 대신 정확도가 떨어집니다. 얼마나 떨어지는지는 4.6절에서 봅니다.

# 3. 추론: 세 단계로 나눠 묻기

---

복잡한 질문을 Memory model에 통째로 던지면 답이 잘 나오지 않습니다. Executive model은 질문을 세 단계로 나눠 묻습니다.

| Stage | Executive model이 하는 일 | 질의 횟수 |
|---|---|---|
| **1. Grounding** | 질문을 **단서 하나씩만 묻는** 작은 질문들로 쪼개 한꺼번에 물음 | 1회 |
| **2. Entity identification** | 받은 답으로 후보를 추리고, 후속 질문으로 **누구(무엇)에 대한 질문인지** 하나로 좁힘 | 최대 7회 |
| **3. Answer seeking & synthesis** | 그 대상에 대해 더 묻고, 모은 답을 종합해 최종 답변 작성 | 최대 8회 |

- Stage 2에서 후보가 나오지 않으면 Stage 3을 건너뛰고 Stage 1의 답만으로 답합니다.
- Memory model의 답은 짧은 문장입니다. **문서가 10배로 늘어도 Executive model이 읽는 양은 같습니다.** 추론 비용이 문서 양과 무관한 이유입니다.
- 주고받는 것은 텍스트뿐입니다. 그래서 API로만 쓸 수 있는 모델도 Executive model이 될 수 있습니다.

# 4. Experiments

---

## 4.1 실험 설정

| Benchmark | 무엇을 보나 | 규모 |
|---|---|---|
| **BrowseComp-Plus** | 여러 문서를 뒤져야 하는 deep research 질문 | 질문 300개, 문서 3,541개 |
| **NarrativeQA** | 책·영화 대본 같은 긴 문서 이해 | 질문 293개, 문서 10개 (문서당 약 66K 토큰) |
| **MuSiQue** | Wikipedia 문단 2~4개를 엮는 multi-hop 추론 | 질문 1,000개, 문서 5,296개 |

- **비교 대상**: BM25, NV-Embed-V2(dense 검색), HippoRAG2(graph RAG), Cartridges(학습된 KV-cache를 LLM에 올리는 방식)
- **Perfect Retrieval**: 정답 근거 문서만 골라 넣어 준 경우. 도달 가능한 상한선입니다.
- **모델**: Generator는 Qwen2.5-32B, Memory는 Qwen2.5-14B, Executive는 Qwen2.5-32B 또는 Gemini-3-Flash

## 4.2 메인 결과

![image_3](https://raw.githubusercontent.com/ohilikeit/automd/master/data/outputs/images/memory_as_a_model/image_3.png)

열은 벤치마크 3개 × Executive model 2개이고, 행은 방법입니다. 맨 위 행이 상한선, 맨 아래 행이 MeMo, 굵은 숫자가 각 열의 1위입니다.

- **NarrativeQA**: 두 열 모두 MeMo가 1위입니다. Gemini-3-Flash 열에서는 53.58%로 2위(26.62%)의 2배이고 상한선(60.41%)에 가깝습니다.
  - 긴 소설은 답에 필요한 정보가 책 전체에 흩어져 있습니다. chunk 몇 개를 검색해서는 답이 나오지 않습니다. MeMo는 그 연결을 학습 단계에서 이미 QA로 만들어 두었습니다.
- **MuSiQue**: 48.30% / 60.20%로 역시 두 열 모두 1위입니다.
- **BrowseComp-Plus**: Gemini 열은 66.67%로 1위입니다. Qwen 열은 54.22%로 HippoRAG2(56.11%)에 조금 뒤집니다.
  - 이 벤치마크의 답은 LLM이 사전에 전혀 모르는 내용입니다. 원문을 그대로 받는 검색 방식이 유리한 조건입니다.

💡 **Executive model만 바꿔도 오릅니다.** 표에서 MeMo 행의 Qwen 열과 Gemini 열을 비교하면 +12.45%p, +26.73%p, +11.90%p입니다. Memory model은 다시 학습하지 않았습니다.

> Qwen2.5-32B로 만든 기억을 Gemini 같은 closed-source 모델에 그대로 꽂아 쓸 수 있습니다. 더 좋은 모델이 나오면 Executive model만 교체하면 됩니다.

## 4.3 엉뚱한 문서가 섞였을 때

![image_4](https://raw.githubusercontent.com/ohilikeit/automd/master/data/outputs/images/memory_as_a_model/image_4.png)

$0 \times N$ 열은 정답 근거 문서만 있는 깨끗한 상태입니다. $1 \times N$ 열은 무관한 문서(distractor)를 같은 수만큼 섞은 상태입니다. 맨 오른쪽 $\Delta$가 둘의 차이입니다.

- **NV-Embed-V2, HippoRAG2**: 4.83~6.22%p 떨어집니다 (빨간 화살표).
- **MeMo**: +0.55%p, -1.77%p로 거의 그대로입니다.

검색기는 비슷해 보이는 문서를 통째로 prompt에 넣습니다. Memory model은 **문서가 아니라 질문에 대한 답**을 돌려줍니다. 질문과 무관한 내용은 답에 실리지 않습니다.

다만 깨끗한 상태($0 \times N$)의 BrowseComp-Plus에서는 HippoRAG2(62.33%)가 MeMo(53.67%)보다 높습니다. **MeMo의 장점은 문서가 지저분한 현실 환경에서 드러납니다.**

## 4.4 Memory model은 얼마나 커야 하나

| Memory model | BrowseComp-Plus (Qwen / Gemini) | NarrativeQA (Qwen / Gemini) | MuSiQue (Qwen / Gemini) |
|---|---|---|---|
| Qwen2.5-1.5B | 44.11 / 61.00 | 24.00 / 47.44 | 42.90 / 59.70 |
| Qwen2.5-14B | **54.22 / 66.67** | **26.85 / 53.58** | **48.30 / 60.20** |

- 클수록 좋습니다. 하지만 **1.5B로도 쓸 만합니다.** MuSiQue + Gemini 조합에서는 차이가 0.5%p뿐입니다.
- 비슷한 크기의 다른 계열(Gemma3-1B, LFM2.5-1.2B)로 바꿔도 결과는 수 %p 안에서 비슷했습니다. 특정 모델에 의존하는 방법이 아닙니다.

## 4.5 무엇이 성능을 만드나

**(1) 5단계 중 하나씩 빼 보기** (Memory model은 Qwen2.5-1.5B)

| 뺀 단계 | NarrativeQA | MuSiQue |
|---|---|---|
| 없음 (전체 사용) | 24.00 | 42.90 |
| Step 3 (verification) | **28.90** | 41.70 |
| Step 4 (entity surfacing) | 23.21 | 39.10 |
| **Step 5 (cross-document)** | **6.37** | **24.17** |

- **Step 5가 가장 중요합니다.** 빼면 NarrativeQA가 24.00에서 6.37로 무너집니다. 학습 QA의 대부분이 이 단계에서 나옵니다.
- **Step 3은 소설에서는 오히려 해가 됩니다.** 빼면 4.9%p 오릅니다. 소설에서는 대명사가 여러 문단에 걸쳐 이어지는 것이 자연스러운데, 이를 결함으로 보고 고치다가 QA를 망가뜨렸습니다. Step 2도 NarrativeQA에서는 도움이 되지 않았습니다.

→ **다른 도메인에 적용할 때는 Step 2, 3을 그대로 쓸지 먼저 확인해야 합니다.**

**(2) 묻는 방식 바꿔 보기** (Memory model은 Qwen2.5-14B)

| 묻는 방식 | BrowseComp-Plus | NarrativeQA | MuSiQue |
|---|---|---|---|
| 한 번에 묻기 (single-turn) | 32.56 | 24.80 | 37.57 |
| 구조 없이 50턴 | 48.67 | **27.19** | 40.57 |
| **3단계 구조 (MeMo)** | **54.22** | 26.39 | **48.30** |

- 한 번에 묻는 방식이 가장 낮습니다. 답을 보고 질문을 고칠 기회가 없습니다.
- 구조 없이 여러 번 묻는 방식은 15턴에서 50턴으로 늘려도 거의 오르지 않았습니다. **많이 묻는 것보다 대상을 먼저 좁히는 순서가 중요합니다.**
- NarrativeQA는 예외입니다. 특정 대상을 찾는 질문이 적어서 Stage 2가 거의 쓰이지 않았습니다.

## 4.6 Model merging: 아낀 비용과 잃은 정확도

NarrativeQA를 둘로 나눠 두 번째 문서 묶음이 나중에 도착하는 상황을 만들었습니다. Merging은 새 묶음만 학습하면 되고 재학습은 전체를 다시 학습해야 합니다.

![image_5](https://raw.githubusercontent.com/ohilikeit/automd/master/data/outputs/images/memory_as_a_model/image_5.png)

왼쪽 패널은 Executive model이 Qwen2.5-32B, 오른쪽은 Gemini-3-Flash입니다. 가로축은 누적 학습 비용(GPU-hour), 세로축은 정확도입니다. 가로 점선들은 baseline의 정확도이고, 맨 위 검은 점선이 상한선입니다.

- **파란 빈 원**이 merging(48 GPU-hour), **주황 원**이 재학습(72 GPU-hour)입니다.
- 두 원을 잇는 선이 trade-off입니다. **비용은 33% 줄고 정확도는 11.0%p(왼쪽), 19.1%p(오른쪽) 떨어집니다.**
- 파란 원은 14가지 merge 설정 중 가장 좋았던 TIES의 결과입니다. 가장 나쁜 설정은 7.85%로 절반 수준입니다.

논문은 merging한 모델도 "모든 검색 baseline을 이긴다"고 씁니다. 오른쪽 패널에서는 맞습니다. 그러나 왼쪽 패널에서는 파란 원(15.81%)이 NV-Embed-V2(20.59%)와 HippoRAG2(21.39%)의 점선보다 **아래**에 있습니다.

문서 묶음이 10개로 늘면 비용 차이는 240 대 1,320 GPU-hour, 5.5배로 벌어집니다.

→ **Merging은 가능성을 확인한 단계입니다. 비용은 확실히 줄지만 정확도 손실이 아직 큽니다.**

# 5. 한계 및 정리

---

### 한계

- **준비 비용이 큽니다.** 데이터셋 하나에 QA 생성 150~240 GPU-hour, Memory model 학습 90~180 GPU-hour가 들었습니다. 특히 Step 5는 문서 그룹이 커질수록 비용이 제곱으로 늘어납니다.
- **얼마나 담을 수 있는지 모릅니다.** 실험은 문서 수천 개 규모입니다. 훨씬 큰 문서 집합을 고정 크기 모델이 감당하는지는 확인되지 않았습니다.
- **출처를 댈 수 없습니다.** 검색을 거치지 않으므로 답이 어느 문서에서 왔는지 보여 주지 못합니다.
- **깨끗한 문서 집합에서는 RAG가 나을 수 있습니다.** 4.3절의 결과가 그렇습니다.

### 정리

| 구성 요소 | 한 줄 요약 |
|---|---|
| **Reflection (5단계 QA 합성)** | 문서 간 연결을 QA로 만드는 Step 5가 성능의 대부분을 결정 |
| **Memory model** | 1.5B로도 작동하고 모델 계열을 가리지 않음 |
| **3단계 질의** | 대상을 먼저 좁히는 순서가 multi-hop 과제에서 효과적 |
| **Model merging** | 비용 33% 절감, 정확도 11~19%p 손실 |

> MeMo는 지식을 둘 네 번째 자리를 제안합니다. prompt도, LLM의 weight도, soft token도 아닌 **별도의 작은 모델**입니다. 큰 모델은 그 모델과 자연어로 대화합니다. 그래서 어떤 LLM과도 결합할 수 있습니다.
