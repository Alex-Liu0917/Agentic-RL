# Agentic Reinforcement Learning Notes - LHR


## Terminologies词汇表


## Naive RL
- Assumptions  
  考虑如下的简单模型(设定): 我们希望agent学习在给定的reward下如何做出一个选择. $X$ 是所有可能的选择构成的(离散)空间; $R(x)$ 是事先给定的reward函数, 描述的是选择x的好坏; $p_\theta (x)$ 是一族由参数 $\theta()$ 参数化的 $X$ 上的概率分布, 描述agent做出选择x的概率, 称为policy. 学习的目标是在给定的概率分布族 $\{ p_\theta(x) \}_{\theta \in \Theta}$ 中找到一个最大化reward的概率分布, 也就是最大化reward的参数 $\theta$, 也就是如下的最优化问题
   
  $$
  \theta_0 = \argmax_{\theta \in \Theta} \mathbb{E}_{x ~ p_\theta} R(x).
  $$

- Optimization  
  下面来说明如何实际计算最大化参数. 假设 $p_\theta$ 关于 $\theta$ 是可导的, 并且暂时忽略 $p_\theta$ 和 $\theta$ 之间的具体依赖关系. 我们可以通过梯度上升来找到最大化参数maximizer:
  
  $$
  \theta_{k + 1} = \theta_k + \alpha * \Delta \theta,
  $$
  
  $$
  \Delta \theta = \nabla_\theta \mathbb{E}_{x ~ p_\theta} R(x) = \nabla_\theta \sum_{x \in X} R(x) p_\theta(x) = \sum_x R(x) p_\theta(x) * \nabla_\theta p_\theta(x) / p_\theta(x) = \mathbb_{x ~ p_\theta} (R(x) \nabla_\theta \ln(p_\theta(x))),
  $$
  
  其中 $\alpha$ 是学习步长learning rate. 

  Remark: 我们得到了update公式 $\Delta \theta = \mathbb_{x ~ p_\theta} (R(x) \nabla_\theta \ln(p_\theta(x)))$. 这个公式直观上在说, **pass**

- Estimation of the Expectation  
  In practice, the expectation $\mathbb{E}_{x ~ p_\theta} R(x)$ is hard to compute explicitly. So we use sampling to estimate it. Recall that the expectation of a random variable $Y$ can be estimated unbiasedly as $(Y_1 + ... Y_n)/n$, where $Y_i$ are independent samplings of $Y$. 

  Therefore, to estimates $\mathbb{E}_{x ~ p_\theta} R(x)$, we take $n$ independent samplings of choices $x$, wrt the sampling distribution  $p_\theta$. 

- Conclusion  
  Put all things together, we have a full undating procedure of this naive RL model.

- Example  
  $X = \{L, R\}$, agent可以选择向左走一步或向右走一步; $R(L) = 0, R(R) = 1$, 向左走不得分, 向右走得一分; $\{ p_\theta(x) ~ B(\theta) \}_{\theta \in [0,1]}$ 是一列 $X$ 上的Bernoulli概率分布, 并且 $p_\theta (R) = \theta, p_\theta (L) = 1 - \theta$. 我们的最优化问题是
  
  $$
  \theta_0 = \argmax_{\theta \in [0, 1]} \mathbb{E}_{x ~ p_\theta} R(x) = \argmax_{\theta \in [0, 1]} \theta = 1.
  $$
  
  从而最终agent学习到的reward $R(x)$ 下的最优策略为: 以概率1向右走一步. (聪明.)


## General RL Set up
有时候游戏不只有一步选择, 也不是每步选择后都立刻有一个reward, 而是要进行多步选择, 最终才能得到一个reward. 还有的时候, 做出选择后并不会必然得到某个结果, 而是按照一定的条件概率得到某个结果. 针对上述两种现象, 我们考虑如下的更广泛的数学模型:

- Assumptions/ Set-up  
  在一个游戏中, agent需要*按顺序*做出 $N$ 个选择, 每个选择会按照一个事先给定的条件概率分布带来一个结果, N步选择后会按照选择的路径得到一个最终评分. 我们希望agent学习最优游戏策略.

  To be specific, we assume that:
  - Action space: $X$ 是每步选择的所有选项(action)构成的(离散)空间. 这里简单起见我们假设每步的选择空间相同. (但其实更一般的每步有不同的选项空间的情况似乎可以通过调整最终reward函数的形式的方式reduce到相同选择空间的情况.) Denote as $\bar{x}_n = (x_1, ..., x_n)$ the sequence of all previous actions. 
  - State space: $\{ S_n \}_{n = 0, 1, ..., N}$ 是每步选择后可能出现的所有结果(state)构成的空间. $S_0$ is the space of initial states. For a game $\omega$, let $\bar{s}_n(\omega) = (s_0, s_1, ..., s_n)$ be the augmented state sequence up to step $n$. 
  - Transition probability: $\{ p(\bar{s}_n | \bar{s}_{n-1}, x_n) \}$ (or $\{ p(\bar{s}_n | \bar{s}_{n-1}, \bar{x}_n) \}$ in a more general setting) is a given family of conditional probability distributions, describing the probability of the n-th state being $s_n \in S_n$ when the previous states are $\bar{s}_{n-1}$ and the choice of action is $x_n$. 
  - Choice probability: $\{ \pi_\theta (x_n | \bar{s}_{n-1}) \}_{\theta \in \Theta}$ is a prescribed parameterized family of conditional probability distributions with unknown parameter, describing the tendency/inclination/preferance of making the n-th choice given the sequence of previous states $\bar{s}_{n-1}$. 
  - Reward: $R(\bar{s}_N, \bar{x}_N)$ is a real-valued reward function that we want to maximize. (In fact, maximize its expectation.) Reward有可能依赖于作出的选择, 例如做不同的选择要付出不同的代价的情况; reward也有可能不止依赖于最终状态 $s_N$, 而同样依赖于中间状态, 例如LLM生成完整句子的情况. 

  Our final goal is to maximize the expectation of the reward:  
  $$ \theta_0 = \argmax_{\theta \in \Theta} \mathbb_\theta R(\bar{s}_N, \bar{x}_N). $$
  (With a given initial state $s_0$.)

- Reformulation of the problem, the advantage function  
  The reward is a final/global reward, but we want a more local reward which allows us to do optimization step-by-step. By the conditional expectation,  
  $$ \begin{align}
        \mathbb{E}_\theta R(\bar{s}_N, \bar{x}_N) &= \mathbb{E}_\theta \mathbb_{\theta, s_N} [R | s_N] \\
        &= \mathbb{E}_\theta \mathbb{E}_{\theta, s_N} \mathbb{E}_{\theta, s_N, x_N} [R | s_N, x_N] \\
        &= ...
     \end{align} $$

  Plug in the transition probability and the choice probability, this is saying that  
  $$ \begin{align}
        \mathbb{E}_\theta R &= \sum_{\bar{s}_N, \bar{x}_N} R(\bar{s}_N, \bar{x}_N) * p(\bar{s}_N = (s_0, ..., s_N), \bar{x}_N = (x_1, ..., x_N) | s_0) \\
        &= \sum_{\bar{s}_{N-1}, \bar{x}_N} \left( \sum_{s_N} R * p(s_N | \bar{s}_{N-1}, x_N) \right) * p(\bar{s}_{N-1}, \bar{x}_N | s_0) \\
        &= \sum_{\bar{s}_{N-1}, \bar{x}_{N-1}} \left( \sum_{x_N} \left( \sum_{s_N} R * p(s_N | \bar{s}_{N-1}, x_N) \right) * \pi_\theta(x_N | \bar{s}_{N-1}) \right) * p(\bar{s}_{N-1}, \bar{x}_{N-1} | s_0) \\
        &= ... \\
        &= 
     \end{align} $$

  Let  
  $$ Q() := $$
  and  
  $$ V() := $$ 
  (to be continued)

- Advantage function  
  Silicon Friend Remark: The conditional expectation and the advantage function, which can be understood as the reward for each step of the choice, is very hard to be computed as an explicit function of $\theta$. We can only estimate it. **What sets different algorithms apart is exactly the estimation of the advantage function.** 
  
  Advantage function $A(\bar{s}, \bar{x})$ 关于参数 $\theta$ 的依赖关系很难显式求出, 从而我们只能想方设法来估计它. **不同的RL算法的最大区别就在于如何估计advantage function.**
