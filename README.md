README: Desafios 1, 2 e 3 — Agente Autônomo no Bomberman com Aprendizado por Reforço
📋 Visão Geral
Este projeto implementa um agente autônomo capaz de jogar Bomberman em uma grade 11x11, utilizando técnicas de Aprendizado por Reforço (Reinforcement Learning). O trabalho foi dividido em três desafios progressivos:

Desafio 1: Modelagem do ambiente (MDP) e definição do estado, ações e recompensas.

Desafio 2: Implementação de um agente baseado em DQN (Deep Q-Network).

Desafio 3: Implementação de um agente baseado em PPO (Proximal Policy Optimization) e comparação experimental com o DQN.

🎮 O Ambiente (BombermanEnv)
O ambiente foi construído seguindo a especificação de um Processo de Decisão de Markov (MDP) e implementado em class BombermanEnv (arquivo class BombermanEnv (1).py).

Características do Ambiente
Grade: 11x11 células.

Ações: 6 ações discretas:

0 = Cima, 1 = Baixo, 2 = Esquerda, 3 = Direita, 4 = Plantar Bomba, 5 = Ficar Parado.

Inimigos: 2 inimigos que se movem aleatoriamente e podem plantar bombas.

Bombas: Timer de 4 passos, alcance de explosão de 2 células, com reação em cadeia.

Recompensas:

+10 por bloco destrutível destruído.

+50 por inimigo eliminado.

+100 por vitória (todos os inimigos mortos).

-100 por morte (atingido por chama ou inimigo).

-1 por passo (incentivo à eficiência).

Representação do Estado (7 Canais)
O estado é um tensor (7, 11, 11) normalizado em [0, 1]. Cada canal representa uma informação específica:

Canal	Informação	Descrição
0	Paredes fixas	Bordas e pilares indestrutíveis
1	Blocos destrutíveis	Obstáculos que podem ser destruídos
2	Bombas	Valor = timer / timer_bomba (urgência da explosão)
3	Chamas ativas	Zonas de perigo imediato
4	Posição do agente	Onde o agente está
5	Posição dos inimigos vivos	Onde estão os alvos
6	Disponibilidade de bomba	Plano constante (1.0 = pode plantar, 0.0 = não pode)
🧠 Desafio 1 — Modelagem do Ambiente
Objetivo: Definir formalmente o MDP (estados, ações, recompensas e transições).

Entregas:

Implementação da classe BombermanEnv com os métodos reset(), step(acao) e _obter_estado().

Lógica de movimentação, plantio de bombas, explosões em cadeia, morte e vitória.

Codificação do estado em 7 canais espaciais (markoviano e invariante à translação).

Destaques técnicos:

O canal 2 (bombas) usa timer / timer_bomba para criar um "gradiente de urgência".

O canal 6 é um plano constante que informa globalmente se o agente pode agir.

A representação espacial preserva a geometria do tabuleiro, permitindo o uso de CNNs.

🕹️ Desafio 2 — DQN (Deep Q-Network)
Objetivo: Treinar um agente usando aprendizado por valor (Q-Learning profundo).

Arquitetura da Rede Neural (DQN_CNN)
Entrada: Tensor (7, 11, 11).

Camadas convolucionais:

Conv2d(7 → 32, kernel 3x3, padding=1) + ReLU.

Conv2d(32 → 64, kernel 3x3, padding=1) + ReLU.

Camadas densas:

Flatten → 64 × 11 × 11 = 7744 valores.

Linear(7744 → 256) + ReLU.

Linear(256 → 6) (Q-values para cada ação).

Hiperparâmetros Principais
Episódios: 1.500.

Batch size: 64.

Gamma (γ): 0.99.

Learning rate: 1e-4.

Epsilon (ε): Inicia em 1.0, decai até 0.05.

Target network update: A cada 25 episódios.

Replay Buffer: Capacidade de 50.000 experiências.

Estratégia de Aprendizado
ε-greedy: Exploração aleatória no início, decaindo para comportamento greedy.

Replay Buffer: Reaproveita experiências passadas (off-policy).

Target Network: Estabiliza o cálculo do alvo de Bellman (r + γ · max Q(s')).

Loss: Smooth L1 Loss.

Resultados (DQN)
Vitória na avaliação final: 100%.

Recompensa média (avaliação): ~203.

Blocos destruídos: ~3,2 por episódio.

Recompensa móvel (treino): ~160.

🚀 Desafio 3 — PPO (Proximal Policy Optimization)
Objetivo: Treinar um agente usando otimização de política, com clipping para estabilidade.

Características do PPO
On-policy: Aprende com dados gerados pela política atual (sem replay buffer).

Clipping: Limita mudanças bruscas na política, mantendo os dados do rollout válidos.

Loss composta: Combina perda da política (clip), perda do valor e bônus de entropia.

Vantagens no Contexto do Bomberman
Estabilidade: Menos propenso a colapsos catastróficos durante o treino.

Máscaras de ação: Lida bem com ações inválidas (ex: andar na parede).

Aprendizado rápido: Converge mais cedo que o DQN.

Resultados (PPO)
Vitória na avaliação final: ~97%.

Recompensa média (avaliação): ~199.

Blocos destruídos: ~2,6 por episódio.

Recompensa móvel (treino): ~175 (superior ao DQN no treino).

Comparação DQN × PPO (Resumo)
Métrica	DQN	PPO
Vitória na avaliação	100%	~97%
Morte na avaliação	0%	~3%
Recompensa média (avaliação)	~203	~199
Inimigos eliminados	~2,0	~2,0
Blocos destruídos	~3,2	~2,6
Recompensa móvel (treino)	~160	~175
Conclusão: O PPO aprende mais rápido, mas o DQN termina com melhor desempenho na avaliação final. Ambos são competentes, mas as diferenças são pequenas e dentro do ruído de um único treinamento. Para conclusões definitivas, seriam necessárias múltiplas sementes.



Sobre o video ele está na pasta Desafio 3 Bomberman(PPO), so salvar o arquivo que e possivel acessar o link do vídeo.






