# Conjunto de aceitação prático do G3

Este diretório descreve o formato do conjunto de holdout. O conjunto real deve ser preparado e revisado separadamente; ele não deve ser gerado a partir dos exemplos usados para treinar a mesma fase.

O arquivo único `g3-acceptance.jsonl` contém exatamente 100 registros:

| category | Quantidade | Conteúdo |
|---|---:|---|
| `phase1_denoising` | 20 | Entrada corrompida e alvo limpo; distância de edição de caracteres de 20–30% |
| `phase2_mixed` | 30 | Perguntas inéditas de intenções variadas, ausentes do dataset SFT |
| `phase3_basic` | 30 | Casos básicos de referência para medir regressão |
| `phase3_difficult` | 20 | Casos difíceis inéditos, ausentes do SFT e do dataset curado da Fase 3 |

Cada linha usa o schema JSONL do dataset G3: `example_id`, `group_id`, `category`, `question`, `answer`, `source`, `language`, `dataset_version`; `quality` deve ser 1.0 e `sensitive` deve ser false. Os IDs precisam ser globalmente únicos.

Exemplo de registro (substitua pelos dados reais revisados):

```json
{"example_id":"phase1-001","group_id":"phase1-001","category":"phase1_denoising","question":"abXdeYgZij","answer":"abcdefghij","source":"human-reviewed-holdout","language":"pt-BR","dataset_version":"g3-acceptance-v1","quality":1.0,"sensitive":false}
```

O exemplo acima demonstra somente o schema e a distância de edição; não é uma amostra linguística útil para treinamento ou aprovação.

A avaliação automática da Fase 2 usa similaridade lexical como filtro, não como medição de coerência semântica. A aprovação humana é obrigatória e vinculada por SHA-256 ao conjunto de aceitação e aos artefatos do modelo. Não altere os cabeçalhos de integridade dos manifestos de revisão.

O pipeline rejeita:
- Perguntas da Fase 2 que aparecem no dataset SFT.
- Alvos da Fase 1 que aparecem no corpus de denoising.
- Perguntas difíceis da Fase 3 que aparecem no SFT ou no dataset curado.
- Perguntas básicas e difíceis duplicadas entre si.
- Casos de aceitação sensíveis ou com qualidade inferior a 1.0.
