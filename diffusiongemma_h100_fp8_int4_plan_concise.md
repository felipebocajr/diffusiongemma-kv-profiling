# Plano objetivo — DiffusionGemma H100/FP8 + KV-cache INT4

## Objetivo

Avaliar o impacto da quantização **INT4 do KV-cache persistente** do DiffusionGemma em:

1. memória;
2. erro numérico;
3. qualidade;
4. throughput.

Comparar apenas:

```text
KV_F16
vs.
INT4_CANVAS256
```

Sem ablação de `group_size`.

---

# Ordem de execução do projeto

A execução segue estritamente esta ordem de gates:

1. **Gate v1-test H100/FP8:** validação metodológica do baseline oficial (sem INT4).
2. **Validação INT4 com cache comprometido em F16:** implementação que desquantiza todo o cache comprometido para F16 antes da atenção e não fornece resultados de throughput.
3. **Atenção lendo o cache INT4 compactado:** runtime que lê o payload INT4 e as escalas F16 sem materializar todo o cache em F16 e sem fallback de atenção.
4. **Comparação final:** avaliação completa de memória, throughput, erro numérico e GSM8K.

---

# Fase 1 — Validação metodológica (Gate v1-test H100/FP8)

Antes de implementar ou avaliar o INT4, o gate de benchmark **v1-test** deve ser obrigatoriamente aprovado em H100 com FP8 e vLLM.

## Configuração do v1-test

- **Modelo:** `google/diffusiongemma-26B-A4B-it` (artefato FP8 oficial no volume persistente).
- **Prompt:** entrada PG-19 (`test`) fixada em 4.096 tokens reais (sem texto sintetizado/repetido).
- **Contrato de geração:** seed 42, até 4 canvases de 256 tokens (máximo de 1.024 tokens de saída), máximo de 48 passos de denoising por canvas e **EOS rigorosamente respeitado**.
- **Backend:** FlashAttention-4 resolvido nativamente (rejeitar fallback silencioso para FA genérico ou atenção padrão).
- **Sampling:** 100% na GPU, sem sincronizações ou transferências para CPU no loop crítico (`.cpu()`, `.numpy()`, etc.).
- **Telemetria:** patch de telemetria versionado registrando forwards causais de prefill, forwards de denoising, tokens finalizados, tempos e utilização de GPU.

## Processo do v1-test no RunPod

Em processos independentes:
1. `--preflight`: inicialização e conferência de ambiente sem geração.
2. `--smoke`: 1 geração única não cronometrada para provar carregamento, FA4, GPU sampling, EOS e telemetria.
3. `--benchmark`: em processo isolado, 1 warmup excluído seguido de 3 medições cronometradas.

*Nota:* O v1-test é uma validação metodológica do ambiente e da instrumentação. Não executar GSM8K, testes estatísticos pareados ou experimento completo de memória nesta etapa. Perfil CUDA deve ser executado em artefato apartado caso necessário, sem contaminar as 3 medições cronometradas.

---

# Fase 2 — Especificação técnica do KV-cache INT4

## Modos de cache

### `KV_F16`
Controle não quantizado:
- modelo em FP8;
- KV-cache persistente em F16;
- caso o runtime exija BF16, registrar evidências e renomear formalmente o controle.

### `INT4_CANVAS256`
- K e V quantizados simetricamente no intervalo $[-7, 7]$, sem zero point;
- dois valores compactados por byte;
- `group_size=256` estritamente fixo;
- escalas F16 independentes por canal para K e para V;
- grupos persistentes imutáveis após commit (escalas e payloads nunca são reescritos);
- quantização de K pré-RoPE; desquantização com aplicação de RoPE nas posições originais durante a leitura; V não recebe RoPE;
- apenas prefill causal pode escrever no cache persistente; K/V transitórios dos passos de refinamento do canvas ativo nunca são persistidos.

## Requisitos de desempenho do runtime INT4
- O caminho final de throughput requer kernel/leitura de atenção customizada sem fallback, sem cópia espelhada em F16 e sem desquantização global do cache para F16 antes de cada atenção.
- A amostragem permanece na GPU sem readback no loop crítico.

---

# Fase 3 — Protocolo de medição final (F16 vs. INT4)

Após aprovação do v1-test e do caminho INT4:

Executar no mesmo Pod, em processos sequenciais independentes (nunca concorrentes):

```text
1. Warmup F16 (excluído)
2. Warmup INT4 (excluído)
3. F16 (medição 1)
4. INT4 (medição 1)
5. INT4 (medição 2)
6. F16 (medição 2)
7. F16 (medição 3)
8. INT4 (medição 3)
```

## Experimento 1 — Erro numérico
- Seed 42, até 4 canvases de 256 tokens (máximo 1.024 tokens), parada por EOS respeitada.
- Medir MSE, MAE e erro máximo de K e V por camada, head e grupo.
- Nas camadas 14 e 29 (head 0), avaliar $QK^T$, probabilidades de atenção e projeção de saída.
- Registrar concordância de tokens, primeiro ponto de divergência e métricas de convergência do denoiser.

## Experimento 2 — Throughput e latência
- Mesma entrada PG-19 de 4.096 tokens.
- O término por EOS é válido e honrado igualmente em ambos os modos; registrar a contagem real de tokens finalizados (não invalidar execuções com menos de 1.024 tokens quando decorrentes de EOS).

### Distinção estrita de métricas
- **TPS observada ($TPS_{observed}$):**
  $$TPS_{observed} = \frac{\text{finalized\_output\_tokens}}{\text{generation\_wall\_time}}$$
  É a taxa real ponta a ponta percebida pela requisição.
- **TPF estilo relatório ($TPF$):**
  $$TPF = \frac{\text{finalized\_output\_tokens}}{\text{denoising\_forwards} + \text{canvases} - 1}$$
- **TPS derivada ($TPS_{derived}$):**
  $$TPS_{derived} = \frac{TPF}{t_{fwd\_denoise}}$$
  Taxa teórica baseada exclusivamente no tempo de forward do denoiser.

*Esclarecimento metodológico:* O valor de 1.456 TPS reportado no Technical Report da DeepMind é uma métrica **derivada** ($TPF / t_{fwd}$), não um throughput observável de ponta a ponta. O benchmark não visa reproduzir cegamente 1.456 TPS nem usar esse valor como comparação direta com $TPS_{observed}$.

## Experimento 3 — Memória do KV-cache
- Medir a capacidade reservada do cache para 1K, 16K, 64K e 128K tokens em `KV_F16` e `INT4_CANVAS256`.
- Isolar a capacidade de tensores/escalas/metadados, excluindo ativações dinâmicas, workspaces CUDA e fragmentação.
- Reportar alocação em GiB e percentual de redução.

## Experimento 4 — Qualidade (GSM8K)
- Executar o split de teste completo e oficial do GSM8K com configurações idênticas entre `KV_F16` e `INT4_CANVAS256`.
- Registrar acurácia / exact match, número de acertos, discrepâncias por exemplo e impactos em TPF/passos de denoising.

---

# Governança de infraestrutura e artefatos

- Pod no RunPod criado somente sob autorização explícita com verificação em tempo real de preço e disponibilidade de H100 `sm_90`.
- Modelo carregado 100% offline do volume persistente (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- Recuperar todos os artefatos, logs e arquivos de telemetria localmente e verificar `SHA256SUMS` antes de qualquer encerramento de Pod.
- Declarar nos relatórios do v1-test: *"Validação metodológica v1; não constitui benchmark final nem reprodução direta dos 1.456 TPS"*.
