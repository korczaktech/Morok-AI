# Corpus pt-BR — Morok G3

Versão: g3-ptbr-v1.1  
Arquivo: `g3_ptbr_v1.jsonl`  
Formato: JSONL UTF-8, um registro canônico por intenção.

## Inventário

- 235 intenções com `example_id` e `group_id` únicos.
- 470 paráfrases curadas, duas por intenção.
- 705 formas de pergunta antes da perturbação dinâmica.
- 42 categorias semânticas.
- Idioma: português brasileiro (`pt-BR`).
- Todos os registros têm resposta de referência e `sensitive=false`.
- Os 131 registros originais vieram da curadoria interna anterior. Outros 104 foram adicionados por expansão assistida, com `quality=0.80` e `review_status=pending-human-review`.
- Nenhum dado pessoal real foi intencionalmente incluído. Os 104 registros novos precisam de revisão factual e linguística humana antes de serem tratados como rótulos finais.

As categorias abrangem conversação, português, matemática, ciências, biologia, química, física, geografia, história, ambiente, economia básica, computação, programação, sistemas, redes, Git, engenharia de software, testes, dados, IA, segurança, privacidade, raciocínio, estudo, escrita, saúde geral, ética e tarefas cotidianas.

## Expansão e robustez

Cada intenção contém uma pergunta canônica e duas paráfrases. O carregador expande até quatro formas por registro; portanto, as três formas atualmente armazenadas são aproveitadas. A expansão é aplicada somente ao split de treino.

A perturbação dinâmica padrão tem probabilidade de 45% por exemplo e pesos condicionais:
- troca de caracteres adjacentes: 20%;
- omissão: 20%;
- substituição por tecla próxima: 20%;
- variação de acentos, caixa e pontuação: 25%;
- repetição e espaçamento: 15%.

Os pesos somam 100%. As mutações são feitas em caracteres Unicode e preservam UTF-8 válido. Validação e teste permanecem limpos.

## Split e prevenção de vazamento

A divisão padrão é feita por `group_id`, seed 42, nas proporções 85%/10%/5%. Com 235 grupos, a implementação atual produz 199 grupos de treino, 23 de validação e 13 de teste. Todas as formas de uma intenção permanecem no mesmo grupo e, consequentemente, no mesmo split.

A expansão e a perturbação são aplicadas somente ao treino. Validação orienta o acompanhamento do treinamento; teste fica reservado à avaliação final.

## Validar o corpus

Na raiz do repositório:

```sh
python3 Morok/Gerações/G3/training/dataset/validate_corpus.py Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl
```

O validador verifica UTF-8, JSONL, campos obrigatórios, versão, idioma, qualidade, ausência de registros sensíveis, duas paráfrases por intenção, IDs únicos, grupos únicos e perguntas duplicadas.

## Treinamento SFT

Compile os alvos necessários:

```sh
cmake -S Morok -B Morok/build -DCMAKE_BUILD_TYPE=Release -DMOROK_BUILD_TESTS=ON -DMOROK_BUILD_APPS=ON
cmake --build Morok/build --target morok_g3_train morok_g3_evaluate morok_g3_reinforce morok_test_g3_training --parallel 2
ctest --test-dir Morok/build --output-on-failure -R g3.training
```

Execute o SFT:

```sh
Morok/build/morok-g3-train Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl Morok/Gerações/G3/training/dataset/metrics-g3-ptbr-v1.jsonl Morok/Gerações/G3/training/dataset/g3-ptbr-v1-sft.morok 10 42 --checkpoint=Morok/Gerações/G3/training/dataset/g3-ptbr-v1.g3ckpt
```

Para retomar uma execução interrompida entre épocas, use a mesma configuração e:

```sh
Morok/build/morok-g3-train Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl Morok/Gerações/G3/training/dataset/metrics-g3-ptbr-v1.jsonl Morok/Gerações/G3/training/dataset/g3-ptbr-v1-sft.morok 10 42 --resume=Morok/Gerações/G3/training/dataset/g3-ptbr-v1.g3ckpt
```

## Avaliação e RL

Avalie o SFT com a mesma seed:

```sh
Morok/build/morok-g3-evaluate Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl Morok/Gerações/G3/training/dataset/g3-ptbr-v1-sft.morok Morok/Gerações/G3/training/dataset/evaluation-g3-ptbr-v1.json 42
```

Depois da inspeção do relatório SFT, execute o RL:

```sh
Morok/build/morok-g3-reinforce Morok/Gerações/G3/training/dataset/g3_ptbr_v1.jsonl Morok/Gerações/G3/training/dataset/g3-ptbr-v1-sft.morok Morok/Gerações/G3/training/dataset/g3-ptbr-v1-rl.morok Morok/Gerações/G3/training/dataset/rl-report-g3-ptbr-v1.json 3
```

O comando RL usa o SFT como política de referência congelada, atualiza uma cópia treinável e compara as políticas no split de teste. O avaliador automático é lexical e não substitui revisão humana.

## Limites de qualidade

A versão 1.1 é um corpus inicial ampliado para iniciar ciclos controlados de SFT e RL. Ela não é um corpus universal nem prova competência geral. As respostas foram preparadas por curadoria interna e ainda precisam de revisão humana independente, especialmente em domínios factuais e técnicos.

Para uma geração de produção, amplie a cobertura com diálogos multi-turno, tarefas de composição e transformação, contexto longo, exemplos adversariais, raciocínio verificável, contraexemplos e teste independente revisado. Não use dados de teste para criar paráfrases de treino. Se dados externos forem adicionados, registre fonte, licença e versão.

## Expansão semântica do corpus da Fase 1

A expansão semântica é uma etapa externa e anterior à corrupção ortográfica. O corpus original permanece imutável. O gerador usa uma API compatível com OpenAI somente durante a preparação dos dados; não adiciona dependência de LLM ao motor, ao treinamento ou à inferência do Morok.

Padrão: 40 paráfrases por frase original; valores permitidos: 30 a 50. O prompt distribui as variações entre formas conversacionais, coloquiais leves, simples, formais claras, sintaxe alternativa, concisas e explicativas. O ato comunicativo e o significado precisam ser preservados: uma afirmação não pode virar pergunta, nem uma hipótese virar certeza.

Configure as variáveis de ambiente sem gravar segredos no repositório:

```sh
export MOROK_LLM_API_KEY="sua-chave"
export MOROK_LLM_MODEL="modelo-de-paráfrase"
# Opcional para provedores compatíveis:
export MOROK_LLM_BASE_URL="https://api.openai.com/v1"

python3 Morok/Gerações/G3/training/dataset/expand_linguistic_variants.py \
  Morok/Gerações/G3/training/dataset/phase1_corpus_ptbr_v1.txt \
  Morok/Gerações/G3/training/dataset/phase1_paraphrases_v1.jsonl \
  --count 40
```

O gerador processa uma frase por chamada, exige exatamente 40 respostas, rejeita duplicatas normalizadas e paráfrases quase idênticas (similaridade textual >= 0,92), e grava cada frase concluída imediatamente para permitir retomada. O TSV `phase1_paraphrases_v1.review.tsv` contém uma linha por candidata. Decisões aceitas: `approved` e `rejected`; não deixe `TODO`.

O manifesto JSONL é material candidato, não corpus de treino. Nenhuma saída de LLM é considerada correta automaticamente. Revise equivalência semântica, gramática, naturalidade pt-BR, fatos, polaridade, modalidade, tempo verbal, quantidades e nomes próprios. Rejeite qualquer alteração de significado. A revisão humana é obrigatória.

Promova somente depois de revisar todas as candidatas:

```sh
python3 Morok/Gerações/G3/training/dataset/promote_linguistic_variants.py \
  Morok/Gerações/G3/training/dataset/phase1_paraphrases_v1.jsonl \
  Morok/Gerações/G3/training/dataset/phase1_paraphrases_v1.review.tsv \
  Morok/Gerações/G3/training/dataset/phase1_corpus_ptbr_v2_expanded_approved.txt
```

A promoção exige 30–50 aprovações humanas por frase, revisão de todas as candidatas, ausência de duplicatas globais e arquivo de saída inexistente. O arquivo original nunca é sobrescrito. O arquivo aprovado mantém cada frase original seguida de suas paráfrases aprovadas.

Só então execute o preparador C++ de ruído:

```sh
Morok/build/morok-g3-prepare-denoising \
  Morok/Gerações/G3/training/dataset/phase1_corpus_ptbr_v2_expanded_approved.txt \
  Morok/Gerações/G3/training/dataset/phase1_denoising_v2.jsonl \
  3 42 0.25
```

Assim, paráfrase semântica e corrupção de caracteres permanecem independentes e ordenadas. Os testes offline podem ser executados sem API:

```sh
python3 -m unittest discover -s "Morok/Gerações/G3/training/dataset" -p "test_linguistic_augmentation.py" -v
```

## Corpus textual da Fase 1 — Denoising

O corpus textual inicial da Fase 1 está em `phase1_corpus_ptbr_v1.txt`. Ele contém 395 linhas de texto, segmentadas pelo preparador em 397 sentenças distintas em português brasileiro, com linguagem cotidiana e formal, descrições, instruções, diálogos curtos e vocabulário de áreas como educação, ciência, tecnologia, meio ambiente, trabalho, transporte, história, economia e atividades diárias.

O conteúdo foi redigido especificamente para este projeto. Não é uma coleta de conversas privadas nem um conjunto de respostas de avaliação. As sentenças são material de treino para reconstrução textual; não devem ser interpretadas como uma base de conhecimento factual validada.

Prepare os pares corrompidos e limpos com o utilitário oficial:

```sh
Morok/build/morok-g3-prepare-denoising \
  Morok/Gerações/G3/training/dataset/phase1_corpus_ptbr_v1.txt \
  Morok/Gerações/G3/training/dataset/phase1_denoising_v1.jsonl \
  3 42 0.25
```

Isso solicita três variantes por sentença, seed 42 e taxa de corrupção de 25%. O preparador separa sentenças pelo fim de frase, remove duplicatas exatas e grava pares no formato JSONL esperado pelo treinador. O corpus textual original deve ser preservado; o JSONL é um artefato derivado e pode ser regenerado.

A validação final deve incluir a execução do utilitário compilado no ambiente do projeto. A existência do arquivo e a revisão estrutural do texto não substituem essa execução nem a avaliação do modelo.

