# 复旦大学硕士论文 LaTeX 工程

本目录基于 `fduMath_thesis-main` 的复旦大学数学科学学院研究生论文模板，
使用 `fduthesis` 的硕士模式：

```latex
\documentclass[type=master,twoside]{fduthesis}
```

当前按应用统计专业学位设置 `degree=professional`。如学校或导师要求学术型，
只需在 `setup.tex` 中将该字段改为 `degree=academic`。

## 个人字段

当前已填写：

```text
author      = 黄宗悍
author*     = Huang Zonghan
supervisor  = 张淑芹
student-id  = 2521010036
```

学院、专业、日期和关键词已经预填，可按实际情况修改。提交盲审版本前，应
按学校通知处理声明页、致谢和成果页。

## 编译

本机使用 XeLaTeX 和 Biber：

```powershell
latexmk -C main.tex
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

模板要求的主流程为：

```text
xelatex -> biber -> xelatex -> xelatex
```

需要安装包含 `fduthesis`、`biblatex-gb7714-2015`、`ctex`、
`algorithm2e` 和 `listings` 的完整 TeX Live 发行版。若本机缺少
`fduthesis`，可从原模板 `source/` 构建或安装对应 TeX Live 包。

本目录已生成 `main.pdf`。若在 Overleaf 编译，请在 Menu 中选择 XeLaTeX，
并将编译器解释器设为 TeX Live。

## 目录

```text
main.tex                 主文件
setup.tex                模板选项、元数据和宏包
references.bib           51 篇参考文献
contents/abstract.tex    中英文摘要
contents/notation.tex    符号表
contents/chapter1.tex    引言
contents/chapter2.tex    相关工作
contents/chapter3.tex    方法
contents/chapter4.tex    数值实验：有限状态环境与开源游戏
contents/chapter4_game.tex 开源游戏数值实验子文件
contents/chapter5.tex    真实推荐数据应用
contents/chapter6.tex    讨论、局限与结论
contents/appendix.tex    附录 A--D
figs/                    论文插图
```

## 结果口径

- `decision` 的主要价值是价值非劣效下的 PPO 优化 epoch 控制；
- 策略版本路由是受控游戏中的补充确认结果，不写成未知变化在线部署；
- 开源游戏属于高保真数值实验，不归入真实数据应用章；
- 不把 epoch 降幅写成 wall-clock 降幅；
- 官方 KuaiRand-Pure 的证据只支持随机曝光下的动作排序结构变化；
- 第三方 `salmon1802/KuaiRand` 必须写作第三方处理版；
- critic 头 soft reset 是未通过开发门槛的负结果，不进入确认；
- Open Bandit、分层监测、暂停更新和日级时间 CUSUM 的负结果必须保留。
