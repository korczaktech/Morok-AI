# Morok G3 — dataset e treinamento supervisionado

Este módulo implementa o pipeline SFT da G3 sobre o backend neural existente. Não cria Core, runtime de inferência ou cópia do motor. A biblioteca é `Morok::G3::Training`; o executável é `morok-g3-train`.

## Corpus oficial de desenvolvimento

O corpus pt-BR versionado está em `dataset/g3_ptbr_v1.jsonl` e é descrito em `dataset/README.md`. A versão atual contém 235 intenções, 470 paráfrases curadas e 705 formas de pergunta em 42 categorias. É adequado para iniciar um ciclo experimental controlado e testar o pipeline, mas não deve ser considerado exaustivo ou suficiente para declarar competência geral. Dos 235 registros, 104 são expansão assistida sinalizada para revisão humana (`review_status=pending-human-review`, `quality=0.80`); não os trate como rótulos revisados.

Valide o arquivo antes de treinar:

```sh
python3 Morok/Gerações/G3/training/dataset/validate_corpus.py Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl
```

## Schema JSONL

Um exemplo por linha. Campos obrigatórios:

- `example_id`: identificador único no dataset;
- `group_id`: família de intenção; paráfrases e variantes da mesma família usam o mesmo valor;
- `category`: categoria da intenção;
- `question`: pergunta original;
- `answer`: resposta de referência;
- `source`: proveniência/origem do rótulo;
- `language`: idioma;
- `dataset_version`: versão do conjunto.

Campos opcionais:

- `quality`: número entre 0 e 1 (default 1);
- `sensitive`: booleano (default false; registros sensíveis são bloqueados por padrão);
- `question_variants`: lista de paráfrases curadas;
- `expansion_axes`: matriz de opções para espaços `{0}`, `{1}` etc. no texto da pergunta.

Os textos são validados como UTF-8 e normalizados em NFC via ICU. IDs duplicados, campos obrigatórios ausentes, valores inválidos e datasets vazios são rejeitados.

## Separação contra vazamento

O split padrão é 85% treino, 10% validação e 5% teste, aplicado a grupos completos por `group_id`. A expansão e as perturbações são executadas somente nos exemplos do split de treino. Validação permanece limpa; teste é mantido separado e não é usado para ajuste de hiperparâmetros.

## Expansão e robustez

A expansão usa variantes curadas em `question_variants` e eixos combinatórios em `expansion_axes`. O algoritmo mantém a pergunta canônica, amostra combinações adicionais com seed determinística, deduplica e respeita o limite de quatro formas por exemplo. Sinônimos, ordem e formalidade precisam ser fornecidos no dataset; o sistema não inventa equivalências semânticas.

A perturbação padrão tem probabilidade de 45% por exemplo e pesos condicionais de 20% swap, 20% drop, 20% tecla próxima, 25% acentos/caixa/pontuação e 15% repetição/espaçamento. As mutações são feitas em caracteres Unicode e preservam UTF-8 válido. Não são aplicadas a validação ou teste.

## Prompt mestre

O SFT e o RL usam o mesmo prompt de sistema, definido em
`include/morok/g3/training/system_prompt.hpp`:

```text
<|system|>Morok: responda em português, com clareza; não invente e admita dúvidas.</|system>
```

O texto foi mantido curto para limitar o custo de contexto de uma arquitetura de
100.000 parâmetros. As tags são bytes UTF-8 comuns; nenhum token especial ou
parâmetro novo foi adicionado.

## Objetivo e otimização

A sequência supervisionada é formada por BOS, pelo prompt mestre em bytes UTF-8 delimitado por `<|system|>` e `</|system|>`, USR, bytes da pergunta, BOT, bytes da resposta e EOS. O prompt mestre também é inserido no contexto de cada pergunta do RL independente. As tags de sistema são texto comum byte-level, não novos IDs de vocabulário: a arquitetura permanece com 261 IDs e exatamente 100.000 parâmetros. A versão do prompt integra o fingerprint de configuração, impedindo retomada de checkpoints criados com outro contrato. O objetivo calcula loss nos bytes da resposta e em EOS; tokens de contexto não recebem loss auxiliar e PAD é ignorado.

Defaults atuais:
- BPTT truncado de 128 passos;
- Cross-Entropy causal com label smoothing 0,05 nos bytes comuns;
- AdamW: beta1=0,9, beta2=0,999 e epsilon=1e-8;
- learning rate inicial 1e-3, warmup de 3% e cosine decay até 1e-5;
- weight decay 1e-3 apenas em matrizes de peso;
- dropout variacional 0,10;
- clipping global L2 em 1,0.

Biases e escala RMSNorm não recebem weight decay. Esses são os defaults implementados no pipeline G3 atual; não confundir com parâmetros de propostas arquiteturais anteriores.

## Checkpoints e telemetria

O treinamento registra loss por exemplo e por época, contagens, updates, seed e norma de gradiente. Checkpoints guardam pesos FP32, momentos AdamW, scheduler, sampler, RNG, fingerprints e configuração. A retomada é validada e ocorre no limite entre épocas.

O fingerprint FNV-1a é usado para identificação/reprodutibilidade local, não como hash criptográfico.

## Execução

Na raiz do repositório:

```sh
cmake -S Morok -B Morok/build -DCMAKE_BUILD_TYPE=Release -DMOROK_BUILD_TESTS=ON -DMOROK_BUILD_APPS=ON
cmake --build Morok/build --target morok_g3_prepare_denoising morok_g3_prepare_replay morok_g3_export_checkpoint morok_g3_train morok_g3_evaluate morok_g3_accept morok_g3_reinforce morok_test_g3_training --parallel 2
ctest --test-dir Morok/build --output-on-failure -R g3.training
```

SFT:

```sh
Morok/build/morok-g3-train Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl Morok/Gerações/G3/training/dataset/metrics-g3-ptbr-v1.jsonl Morok/Gerações/G3/training/dataset/g3-ptbr-v1-sft.morok 10 42 --checkpoint=Morok/Gerações/G3/training/dataset/g3-ptbr-v1.g3ckpt
```

Avaliação independente do SFT:

```sh
Morok/build/morok-g3-evaluate Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl Morok/Gerações/G3/training/dataset/g3-ptbr-v1-sft.morok Morok/Gerações/G3/training/dataset/evaluation-g3-ptbr-v1.json 42
```

RL independente (não requer executar SFT):

```sh
Morok/build/morok-g3-reinforce Morok/Gerações/G3/rl/dataset/g3_rl_ptbr_v1.jsonl Morok/Gerações/G3/training/dataset/g3-ptbr-v1-rl.morok Morok/Gerações/G3/training/dataset/rl-report-g3-ptbr-v1.json 3 42
```

O RL inicializa uma política própria a partir da seed, usa quatro candidatas por prompt, baseline móvel por categoria, retorno descontado e avaliador de referência lexical. O fluxo RL exclui exemplos sensíveis e registros com `quality<1.0`, evitando usar exemplos pendentes de revisão humana como alvo de recompensa. A penalidade KL contra uma política congelada é opcional e fica desativada por padrão; o CLI independente não carrega modelo SFT. O avaliador não garante verdade factual, segurança ou qualidade semântica; use revisão humana antes de tratar o resultado como modelo de produção.

## Limitações conhecidas

- As paráfrases são curadas manualmente; não há gerador semântico externo.
- A cobertura atual não representa todos os assuntos, estilos, diálogos ou tarefas que um assistente geral pode receber.
- A rubrica RL baseada em referências pode favorecer semelhança lexical e precisa de auditoria para evitar reward hacking.
- A qualidade linguística e factual depende de revisão independente; testes sintéticos de CI não comprovam qualidade do modelo.


## Analisador automático de respostas

O executável `morok-g3-analyze` executa inferência real com o artefato G3 e compara cada resposta gerada com a resposta de referência do corpus. Para cada intenção, analisa a pergunta canônica e suas duas paráfrases: 235 intenções × 3 formas = 705 tentativas.

A métrica `Nivel lexical` é similaridade textual normalizada por distância de edição em bytes UTF-8, apresentada de 0% a 100%. O status `CORRETO` é atribuído quando a similaridade alcança o limiar configurado; caso contrário, aparece `INCORRETO`. O padrão do workflow é 80%, configurável pelo input `limiar_lexical` ao iniciar a execução.

O analisador usa decodificação gulosa (temperatura 0 e Top-K 1), gera uma resposta por pergunta e escreve uma linha verde para sucesso ou vermelha para falha nos logs do GitHub Actions, no formato:

```text
Sucesso | Pergunta 001/705 | CORRETO | Nivel lexical: 92.4%
```

Cada tentativa também é registrada em `answer-analysis.jsonl`, com pergunta, resposta de referência, resposta gerada, nível lexical, limiar e classificação. O relatório é salvo junto ao artefato do ciclo SFT ou da execução RL.

**Limite:** similaridade lexical é uma verificação automática de proximidade textual, não uma prova de equivalência semântica ou factual. Respostas corretas formuladas com palavras diferentes podem receber pontuação baixa; respostas lexicalmente parecidas também podem conter erros de significado. Os resultados devem ser tratados como sinal de triagem, não como avaliação humana definitiva.


## Avaliação prática e autorização das etapas

O executável `morok-g3-accept` avalia um conjunto de aceitação separado do corpus de treinamento. Ele não usa o split de treino para aprovar o próprio modelo.

As categorias e quantidades são contratos obrigatórios:

- `phase1_denoising`: exatamente 20 pares de texto corrompido e texto limpo.
- `phase2_mixed`: exatamente 30 perguntas inéditas de diferentes intenções.
- `phase3_basic`: exatamente 30 perguntas básicas para regressão.
- `phase3_difficult`: exatamente 20 perguntas difíceis para refinamento.

A Fase 1 exige distância de edição por caracteres entre entrada e alvo de 20–30% e mede recall de palavras-chave (meta de 85%). A Fase 2 usa similaridade lexical de 80% como filtro automático e exige ao menos 27/30 casos. Isso não mede coerência semântica: a revisão humana continua obrigatória. A Fase 3 compara o candidato com o modelo aprovado da Fase 2: nenhuma regressão nos 30 casos básicos e melhora mensurável em pelo menos 18 dos 20 casos difíceis.

A aprovação humana é registrada em TSV, uma linha por `example_id`:

- Fases 1 e 2: `example_id<TAB>approved` ou `example_id<TAB>rejected`.
- Fase 3: casos `phase3_basic` usam `approved` ou `regressed`; casos `phase3_difficult` usam `improved` ou `not_improved`.

A revisão exige 17/20 aprovações humanas na Fase 1, 27/30 na Fase 2 e, na Fase 3, 30/30 casos básicos aprovados e pelo menos 18/20 difíceis marcados como melhorados. Sem manifesto de revisão, o relatório fica pendente e o checkpoint não pode ser promovido.

Exemplos:

```sh
Morok/build/morok-g3-accept phase1 acceptance.jsonl candidate.morok phase1-report.jsonl review-phase1.tsv
Morok/build/morok-g3-accept phase2 acceptance.jsonl candidate.morok phase2-report.jsonl review-phase2.tsv
Morok/build/morok-g3-accept phase3 acceptance.jsonl candidate.morok phase3-report.jsonl phase2-approved.morok review-phase3.tsv
```

O status lexical é apenas uma triagem automatizada. Não é uma prova de verdade factual, coerência, segurança ou equivalência semântica.


## Pipeline sequencial automatizado

O script `scripts/run_pipeline.py` coordena as três fases e só promove um checkpoint depois da aprovação automática e da revisão humana. O RL não é chamado pelo script.

Pré-requisitos de dados:
- Corpus textual pt-BR para o denoising: `Morok/Gerações/G3/training/dataset/phase1_corpus_ptbr_v1.txt` (395 linhas de texto, segmentadas em 397 sentenças; detalhes e comando de preparação em `dataset/README.md`).
- Dataset SFT da Fase 2.
- Dataset curado da Fase 3 com 500 a 1.000 exemplos difíceis revisados.
- Um único JSONL de aceitação independente com 20 casos `phase1_denoising`, 30 `phase2_mixed`, 30 `phase3_basic` e 20 `phase3_difficult`.

O dataset SFT da Fase 2 é filtrado antes do treino: registros com qualidade inferior a 1.0, sensíveis ou pendentes de revisão humana são excluídos. No corpus v1.1, isso mantém apenas as 131 intenções originais revisadas e exclui as 104 expansões pendentes. O dataset curado da Fase 3 não deve conter os casos do conjunto de aceitação. O replay é extraído automaticamente apenas dos índices do split de treino guardados no checkpoint aprovado da Fase 2; validação e teste não são copiados. O preparador combina o replay com os exemplos difíceis e rejeita IDs e perguntas duplicados.

Compile os executáveis:

```sh
cmake -S Morok -B Morok/build -DCMAKE_BUILD_TYPE=Release -DMOROK_BUILD_TESTS=ON -DMOROK_BUILD_APPS=ON
cmake --build Morok/build --target morok_g3_prepare_denoising morok_g3_prepare_replay morok_g3_export_checkpoint morok_g3_train morok_g3_accept morok_test_g3_acceptance --parallel 2
```

Execute o ciclo:

```sh
python3 Morok/Gerações/G3/training/scripts/run_pipeline.py \
  --prepare-denoising Morok/build/morok-g3-prepare-denoising \
  --prepare-replay Morok/build/morok-g3-prepare-replay \
  --export-checkpoint Morok/build/morok-g3-export-checkpoint \
  --train Morok/build/morok-g3-train \
  --accept Morok/build/morok-g3-accept \
  --corpus Morok/Gerações/G3/training/dataset/phase1_corpus_ptbr_v1.txt \
  --phase2-dataset Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl \
  --phase3-curated-dataset caminho/para/phase3-curated.jsonl \
  --acceptance-dataset caminho/para/g3-acceptance.jsonl \
  --run-dir Morok/Gerações/G3/training/runs/cycle-001
```

Configuração de referência: Fase 1 até 30 épocas (LR 1e-3), Fase 2 até 50 (LR 5e-4) e Fase 3 até 5 (LR 1e-4). Todas usam Early Stopping, parada adicional por divergência persistente entre treino e validação e checkpoint por época. Os limites são tetos, não metas de treinamento.

Na primeira execução, o script cria relatórios e arquivos `review/*.template.tsv` com `TODO`. Inspecione cada resposta no relatório JSONL, substitua cada `TODO` por uma decisão válida e salve como `phase1.tsv`, `phase2.tsv` ou `phase3.tsv`. Execute novamente com o mesmo `--run-dir`: os artefatos de treinamento concluídos serão reutilizados, sem treinar novamente. Uma etapa sem aprovação não permite iniciar a próxima.

Se o processo for interrompido entre épocas, o script retoma do checkpoint `last` com o mesmo fingerprint e o mesmo checkpoint inicial. Se o treinamento já terminou mas a exportação do modelo foi interrompida, o checkpoint `best` pode ser exportado novamente por `morok-g3-export-checkpoint`.

O pipeline gera um checkpoint `.approved.g3ckpt` por fase. O modelo final `.morok` é um artefato FP32 para inferência. O script não inicia o treinamento por conta própria até ser executado explicitamente pelo usuário.


Na Fase 2 e na Fase 3, `--question-corruption-rate=0.25` gera uma mistura determinística por seed: 40% de perguntas limpas, 30% com cerca de 10% de caracteres alterados e 30% com cerca de 25% alterados. A Fase 1 não recebe uma segunda corrupção durante o treinamento.

## Expansão semântica do corpus antes do Colab

Antes do treino de denoising, execute a expansão semântica documentada em `dataset/README.md`. O padrão gera 40 paráfrases por sentença (configurável entre 30 e 50) com API compatível com OpenAI. O processo grava manifesto JSONL e TSV de revisão, sem aprovar automaticamente nenhuma candidata.

Depois da revisão humana, o promotor gera `phase1_corpus_ptbr_v2_expanded_approved.txt`. O notebook de Colab usa exclusivamente esse arquivo aprovado; ele não volta silenciosamente ao corpus original. Só depois da promoção o preparador C++ injeta ruído ortográfico, com 3 variantes, seed 42 e taxa 0.25. A geração semântica nunca é misturada ao binário de corrupção.

## Treinamento no Google Colab

O treinamento experimental da Fase 1 pode ser executado no Google Colab pelo notebook:

`colab/Morok_G3_Fase1_Denoising.ipynb`

O notebook:
1. monta o Google Drive para persistência;
2. clona a branch `main`;
3. instala CMake, Ninja, SQLite e ICU;
4. compila o preparador de denoising e o treinador G3;
5. executa os testes de treinamento;
6. gera o JSONL a partir de `phase1_corpus_ptbr_v1.txt`;
7. executa até 30 épocas com early stopping e checkpoints;
8. grava modelo, checkpoints e métricas no Google Drive.

Use runtime CPU. O backend atual é C++ sem kernels CUDA, portanto selecionar GPU no Colab não acelera este treinamento. Os checkpoints são persistidos no Drive para permitir retomada após desconexões; mantenha a mesma pasta de execução e a mesma configuração ao retomar.

**Separação de responsabilidades:** GitHub Actions permanece ativo para compilação, testes automatizados e validação de integração. O Colab passa a ser o ambiente de execução do treinamento experimental. Os workflows atuais não executam o treinamento do modelo.

Este notebook executa somente a etapa de denoising da Fase 1. Ele não aprova a fase automaticamente: ainda é necessário executar o conjunto independente de aceitação e concluir a revisão humana definida acima. As Fases 2 e 3 continuam dependentes de seus respectivos dados revisados.

