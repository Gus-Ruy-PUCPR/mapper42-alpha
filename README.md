# mapper42-alpha

Bancada de testes de **estratégias de treino** para segmentação de instância de prédios (AI4SDG 2026, Track 1).
Cada rodada é medida pela métrica da competição, o **Mask AP@[0.50:0.95]**, com o mesmo avaliador COCO
para todos os modelos. O objetivo é escolher como treinar o modelo da 2ª rodada, não entregar esse modelo.

Estado atual: **fase P1 do plano v2 concluída**. Já existem o ambiente, o formato de dados, o avaliador, a família
RF-DETR-Seg e a interface, além das estratégias de treino em etapas, da ajuda em cada campo e das listas de seleção.
A família YOLO (Ultralytics) foi removida em 06/11/2026: não será usada no modelo final.

## Instalação no Windows

Pré-requisitos:

- **Driver NVIDIA 580 ou mais novo** (o PyTorch atual usa CUDA 13). Confira com `nvidia-smi`.
  Você **não** precisa instalar o CUDA Toolkit: o PyTorch já traz o runtime CUDA no pacote.
- **Python 3.11 ou mais novo** no PATH (o projeto foi testado com o 3.14.7).

Dê duplo clique em `scripts\setup.bat` (ou rode `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1`).

O script cria o ambiente virtual em `.venv`, **dentro da pasta do projeto**, instala o PyTorch com CUDA 13.0 e as
demais dependências, grava as versões exatas em `requirements.lock.txt` e roda `scripts/check_env.py`.
Nada é instalado no sistema: para remover tudo ao fim do projeto, basta apagar a pasta do projeto
(e, se quiser liberar espaço, o cache do pip em `%LOCALAPPDATA%\pip\Cache`).
Se o check acusar "Build compilada para sm_75: NÃO", a build do PyTorch não suporta a sua GPU: avise.

### Pastas de dados fora do OneDrive

Datasets, checkpoints e pesos somam vários GB. Copie `settings.example.yaml` para `settings.yaml` e aponte
para uma pasta fora do OneDrive (ex.: `C:/mapper42-dados`). Sem `settings.yaml`, tudo fica em subpastas do projeto.

## Primeiro uso (15 minutos)

Ative o ambiente (`.venv\Scripts\Activate.ps1`) e, nesta pasta:

```powershell
python scripts\check_env.py                        # ambiente ok?
python -m pytest                                   # testes (inclui: avaliador dá AP = 1,0 com o gabarito)
python -m mapper42.data.synthetic                  # dataset sintético de teste
python -m mapper42.jobqueue add configs\smoke_dummy.yaml --start    # pipeline sem GPU
python -m mapper42.jobqueue add configs\smoke_rfdetr_seg.yaml --start  # 1º treino real na GPU (poucos minutos)
```

Ou dê duplo clique em `scripts\run_tests.bat`, que roda tudo isso e grava o resultado em `test_output.txt`.

Depois abra a interface: `scripts\run_app.bat` (abre `http://localhost:8501`).

## Interface

| Página | Para quê |
| --- | --- |
| Início | Ambiente (GPU, versões), pastas, contagens |
| Novo experimento | Formulário gerado do schema; carregar/salvar YAML; varredura; enviar para a fila |
| Execuções | Fila, época atual, log, curvas por época, parar rodada |
| Comparar | Tabela com Mask AP de todas as rodadas, média ± desvio por parâmetro, curvas lado a lado, CSV |
| Dataset | Estatísticas, histogramas, imagens com os polígonos desenhados, criação do sintético |

O treino nunca roda dentro da interface: ela grava um YAML na fila e um processo separado (o *worker*) executa
uma rodada por vez. Fechar o navegador não interrompe nada.

## Como uma rodada funciona

```
YAML  ->  fila  ->  runner  ->  adaptador.train()  ->  adaptador.predict_coco()  ->  avaliador COCO
                                                   ->  adaptador.export_onnx()   ->  avaliador COCO (ONNX, CPU)
```

Cada rodada tem uma pasta em `runs/`:

| Arquivo | Conteúdo |
| --- | --- |
| `config.yaml` | Configuração exata usada |
| `status.json` | Estado (queued, running, done, failed, stopped), horários, erro |
| `progress.json` | Época atual |
| `log.txt` | Saída do treino |
| `metrics.json` | Mask AP, AP50, AP75, AP por tamanho, AR; mesmo conjunto para o ONNX; tempo, VRAM, parâmetros |
| `train/` (ou `s1_*/`, `s2_*/` por etapa) | Arquivos da biblioteca: checkpoints (`checkpoint_best_total.pth`), `results.csv` |
| `export/model.onnx` | Modelo exportado |
| `export/model_meta.json` | O que fica fora do ONNX: resolução, normalização, `num_select`, pós-processamento |
| `dataset_rfdetr/` | Dataset no layout que o RF-DETR lê (hardlinks das imagens, sem duplicar espaço) |
| `curves.csv` | Métricas por época, contínuas entre as etapas (coluna `stage`) |
| `train_args.yaml` | Argumentos exatos passados à biblioteca em cada etapa |

Os pesos pré-treinados do RF-DETR são baixados para `weights/` (variável `RF_HOME`), nunca para a pasta do usuário.

## Configuração

Um experimento é um YAML com as seções `experiment`, `data`, `model`, `train`, `optimizer`, `scheduler`,
`options`, `augment`, `eval`, `export` e, opcional, `sweep`. Os parâmetros comuns a todos os modelos, com limites,
estão em `mapper42/config/schema.py`. A seção `options` muda com a família: cada uma declara as suas em
`mapper42/families/<família>.py` (no RF-DETR, os pesos das perdas `cls`, `mask_ce` e `mask_dice`). YAMLs antigos
com `loss:` são convertidos sozinhos. Um parâmetro digitado errado vira erro (não é ignorado em silêncio), com a
mensagem em português dizendo a seção e o campo.

Na interface, o **?** ao lado de cada campo explica o que o parâmetro é e como influencia o modelo (textos em
`mapper42/config/help.py`). Valores fixos (otimizador, scheduler, estratégia, dispositivo, tamanho da imagem...)
aparecem em listas de seleção, e campos que não se aplicam à combinação escolhida ficam desativados com o motivo.

### Estratégias de treino

`train.strategy` define de onde o modelo parte e o que treina:

| Estratégia | O que faz | Parâmetros |
| --- | --- | --- |
| `finetune` (padrão) | Treina a rede toda a partir do pré-treino | `model.freeze` opcional |
| `feature_extraction` | Backbone congelado; só a cabeça aprende | — |
| `two_stage` | Cabeça primeiro, depois tudo descongelado com LR menor e sem warmup | `train.head_epochs`, `train.unfreeze_lr_ratio` |
| `scratch` | Pesos aleatórios, sem pré-treino | — |
| `custom` | Etapas definidas à mão (tabela editável na interface) | `train.stages` |

O congelamento é por **parte do modelo**, não por número. O RF-DETR só congela o encoder inteiro (`backbone`);
`backbone_neck` e `layers` existem para famílias organizadas em lista de camadas (hoje, só o `dummy`) e dão erro
de validação com o RF-DETR. Cada etapa começa do melhor checkpoint da anterior, e a rodada mostra uma curva
contínua (`curves.csv`, com a coluna `stage`).

`model.init_from` começa dos pesos de uma rodada anterior (escolha na lista) ou de um arquivo `.pth`.

Varredura: uma rodada por valor.

```yaml
sweep:
  optimizer.lr: [0.0005, 0.001, 0.002]
  experiment.seed: [1, 2, 3]     # opcional: repetir com sementes diferentes (3 × 3 = 9 rodadas)
```

Experimentos prontos em `configs/` (RF-DETR-Seg Small): `E0_*` (baseline), `E1_*` (otimizadores),
`E2_*` (scheduler), `E3_*` (estratégias de treino) e os testes `smoke_*`. E1 a E3 apontam para o dataset
`crowdai_8k`; troque `data.dataset` antes de rodar.

### O que cada família suporta hoje

| Parâmetro | RF-DETR-Seg (1.11.2) | Observação |
| --- | --- | --- |
| Variantes | nano, small, medium, large | XLarge/2XLarge não cabem em 8 GB |
| Resolução (`data.imgsz`) | múltiplo de 24 (12 no Nano) | Padrão: 312 / 384 / 432 / 504 |
| Otimizador | AdamW, Adam, SGD, NAdam, RAdam, Adamax, RMSprop | Qualquer `torch.optim` pelo nome |
| Scheduler | `step` (LR cai 10× numa época) ou `cosine` + warmup | |
| LR do backbone diferente | sim (`optimizer.lr_backbone_ratio`) | Vira o `lr_encoder` |
| Gradient clipping | sim (`train.clip_grad`) | Padrão 0,1 |
| Pesos das perdas | classificação, máscara BCE, máscara Dice | `options.cls`, `options.mask_ce`, `options.mask_dice` |
| Acúmulo de gradiente | sim (`train.grad_accum`) | |
| Augmentation | flips, rotação 90°, rotação livre, brilho/contraste, multi-escala | Padrão = preset aéreo da biblioteca |
| Estratégias e etapas | sim | Congela só o encoder inteiro (`freeze = backbone`) |
| Prédios por imagem | até 100 (Nano/Small), 200 (Medium/Large) | Limite do modelo (`num_select`) |
| Exportação ONNX | sim | Lote dinâmico opcional; tamanho de imagem fixo |

### Como adicionar uma família de modelos

1. **`mapper42/families/<nome>.py`**: um `SPEC = FamilySpec(...)` com variantes (e o múltiplo exigido em
   `data.imgsz`), valores de `freeze` aceitos, campos que a família ignora (com o motivo), opções próprias
   (um modelo Pydantic) e o texto de ajuda de cada opção. Este arquivo não importa a biblioteca do modelo.
2. **`mapper42/adapters/<nome>_adapter.py`**: `train`, `predict_coco` (máscaras + nota no formato COCO) e
   `export_onnx`.
3. **Registrar** o `SPEC` em `mapper42/families/__init__.py`.
4. **Rodar o teste de contrato:** `python -m pytest tests/test_contract.py` confere a declaração. Com
   `MAPPER42_SLOW=1`, roda também o ciclo completo na CPU: 1 época, previsão, Mask AP, ONNX e AP do ONNX igual
   ao do PyTorch. O `run_tests.bat` liga isso.
5. Criar um `configs/smoke_<nome>.yaml` e acrescentar uma linha na tabela acima.

Schema, interface, ajuda e varredura leem tudo do registro; não é preciso mexer neles.

## CrowdAI (dataset público de teste)

Baixe o *Mapping Challenge* no site do AIcrowd e rode:

```powershell
python -m mapper42.data.prepare_crowdai --images "C:/caminho/train/images" `
    --annotations "C:/caminho/train/annotation-small.json" `
    --name crowdai_8k --n-train 8000 --n-val 1500 --scale 0.6
```

Remove duplicatas (o CrowdAI tem muitas), sorteia com semente fixa e grava `split.json` com a divisão.
`--scale 0.6` simula 0,5 m a partir de 0,3 m. **Dado externo: nunca entra no modelo da competição.**

## Estrutura

```
app/                 interface Streamlit (Home.py + pages/)
mapper42/
  config/            schema Pydantic (campos comuns), ajuda dos campos (help.py), mensagens de erro, varredura
  families/          o que cada família suporta: variantes, freeze, opções próprias (leve, sem torch)
  data/              formato de dataset, sintético, preparação do CrowdAI
  adapters/          um adaptador por família: treino, previsão e exportação (rfdetr, dummy de teste)
  eval/              avaliador COCO único
  strategy.py        estratégias de treino -> etapas; congelamento por parte do modelo
  runner.py          executa uma rodada
  jobqueue.py        fila sequencial e worker
  runs.py            leitura das rodadas para a interface
configs/             YAMLs dos experimentos
scripts/             instalação, verificação do ambiente, atalho da interface
tests/               testes (python -m pytest)
```

## Próximas fases

Ordem decidida: **P3 antes da P2**, porque os dados oficiais chegam em 7 dez 2026.

- **P3, dados e entrega**:
  - importadores (COCO, YOLO-seg, máscaras PNG, GeoTIFF 8/16 bits + GeoJSON/shapefile);
  - pré-processamento salvo com o dataset;
  - tiles com sobreposição;
  - divisão por grupo e k-fold geográfico;
  - inferência só com ONNX Runtime, juntando os prédios cortados nas bordas dos tiles.
- **P2, treinador PyTorch próprio**:
  - Mask R-CNN (torchvision) primeiro;
  - otimizador, scheduler e perda escolhidos por nome + argumentos;
  - LR do backbone separado e perdas de máscara (BCE, Dice, Focal);
  - EMA e retomada de treino interrompido.
- **P4, extras**: RF-DETR-Seg (Apache 2.0), Optuna, análise de erros (TIDE), quantização INT8, Linux/Docker,
  relatório automático.

## Avisos

- RF-DETR e RF-DETR-Seg são **Apache 2.0** (todos os tamanhos Seg). Os pesos pré-treinados são do COCO.
- O RF-DETR-Seg Nano/Small prevê **no máximo 100 prédios por imagem**. Em áreas densas, isso limita o AP;
  tiles menores (fase P3) ou as variantes Medium/Large (200) contornam.
- O avaliador usa até `eval.max_det` (padrão 300) previsões por imagem, não o limite 100 do COCO,
  porque áreas densas passam de 100 prédios.
