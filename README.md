# mapper42-alpha

Bancada de testes de **estratégias de treino** para segmentação de instância de prédios (AI4SDG 2026, Track 1).
Cada rodada é medida pela métrica da competição, o **Mask AP@[0.50:0.95]**, com o mesmo avaliador COCO
para todos os modelos. O objetivo é escolher como treinar o modelo da 2ª rodada, não entregar esse modelo.

Estado atual: **fase 0 e fase 1 do plano** (ambiente, dados, avaliador, família YOLO, interface v1).

## Instalação no Windows

Pré-requisitos:

- **Driver NVIDIA 580 ou mais novo** (o PyTorch atual usa CUDA 13). Confira com `nvidia-smi`.
  Você **não** precisa instalar o CUDA Toolkit: o PyTorch já traz o runtime CUDA no pacote.
- **Python 3.11 ou mais novo** no PATH.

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
python -m mapper42.jobqueue add configs\smoke_yolo26n.yaml --start  # 1º treino real na GPU (poucos minutos)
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
| `train/` | Arquivos da biblioteca: checkpoints, `results.csv`, gráficos |
| `export/model.onnx` | Modelo exportado |

## Configuração

Um experimento é um YAML com as seções `experiment`, `data`, `model`, `train`, `optimizer`, `scheduler`, `loss`,
`augment`, `eval`, `export` e, opcional, `sweep`. Todos os parâmetros, com descrição e limites, estão em
`mapper42/config/schema.py`. Um parâmetro digitado errado vira erro (não é ignorado em silêncio).

Varredura: uma rodada por valor.

```yaml
sweep:
  optimizer.lr: [0.0005, 0.001, 0.002]
  experiment.seed: [1, 2, 3]     # opcional: repetir com sementes diferentes (3 × 3 = 9 rodadas)
```

Experimentos prontos em `configs/`: `E0_*` (baselines), `E1_*` (otimizadores), `E2_*` (scheduler) e os testes `smoke_*`.

### O que cada família suporta hoje

| Parâmetro | Ultralytics | Observação |
| --- | --- | --- |
| Otimizador | SGD, MuSGD, Adam, Adamax, AdamW, NAdam, RAdam, RMSProp, auto | `auto` ignora o `lr` e escolhe sozinho |
| Scheduler | linear ou cosseno + warmup | Outros schedulers do PyTorch: fase 3 |
| LR do backbone diferente | não | Fase 3 (Mask R-CNN, laço próprio) |
| Gradient clipping configurável | não | Fixo dentro do Ultralytics |
| Pesos das perdas | box, cls, dfl | O YOLO26 não usa DFL |
| Acúmulo de gradiente | sim (`train.grad_accum`) | Vira o `nbs` do Ultralytics |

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
  config/            schema Pydantic e varredura
  data/              formato de dataset, sintético, preparação do CrowdAI
  adapters/          um adaptador por família (ultralytics, dummy de teste)
  eval/              avaliador COCO único
  runner.py          executa uma rodada
  jobqueue.py        fila sequencial e worker
  runs.py            leitura das rodadas para a interface
configs/             YAMLs dos experimentos
scripts/             instalação, verificação do ambiente, atalho da interface
tests/               testes (python -m pytest)
```

## Próximas fases

- **F2**: adaptador RF-DETR-Seg (Apache 2.0; aceita qualquer otimizador e scheduler do PyTorch).
- **F3**: Mask R-CNN (torchvision) com laço próprio: qualquer scheduler, LR por camada, pesos de cada perda,
  página de inspeção de erros (TIDE).

## Avisos

- Ultralytics é **AGPL-3.0**; a aceitação na entrega ainda não foi confirmada pelos organizadores.
- O avaliador usa até `eval.max_det` (padrão 300) previsões por imagem, não o limite 100 do COCO,
  porque áreas densas passam de 100 prédios.
