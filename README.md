# Rumor Spreading Models in Social Networks

![УКУ | Динамічні системи](https://img.shields.io/badge/%D0%A3%D0%9A%D0%A3-%D0%94%D0%B8%D0%BD%D0%B0%D0%BC%D1%96%D1%87%D0%BD%D1%96%20%D1%81%D0%B8%D1%81%D1%82%D0%B5%D0%BC%D0%B8-257de0)

> [!IMPORTANT]
> Демо: <kbd><a href="https://rumor-spreading.partum55.me">rumor-spreading.partum55.me</a></kbd>

> Презентація: <kbd><a href="https://canva.link/8t8b04dk368r2uv">canva.link</a></kbd>

![Чутка розходиться мережею](figures/15_rumor_spread.gif)

*Симуляція Maki–Thompson на мережі: сині ще не чули, помаранчеві розповідають, зелені знають, але мовчать.*

## Релевантність та застосування

- Хибні новини ретвітять на 70% частіше за правдиві (Vosoughi та ін., 2018, близько 126 тисяч каскадів у Twitter).
- Спростування часто спізнюється: Community Notes на X зменшують поширення поста на 61.2%, але для всієї системи лише на 14.9%, бо з'являються пізно (Nature Communications, 2026).
- Кризові штаби і платформи знають, що робити (спростовувати, попереджати), але не мають оцінки, скільки це дає і коли вже пізно.

Модель відповідає на два питання: скільки людей дізнаються чутку і до якого моменту втручання ще щось змінює.

## Модель

Компартментна модель ISS, аналог епідемічної SIR:

| Група | Хто це |
|---|---|
| $I$, ignorant | ще не чув |
| $S$, spreader | знає і розповідає |
| $R$, stifler | знає, але мовчить |

Поширювач передає чутку зі швидкістю $\beta$ і замовкає, коли зустрічає того, хто вже знає, зі швидкістю $\alpha$. У Daley–Kendall при зустрічі двох поширювачів замовкають обидва, у Maki–Thompson лише той, хто подзвонив. Безрозмірна система для MT:

$$I' = -\rho I S,\qquad S' = S\big((1+\rho)I - 1\big),\qquad \rho = \beta/\alpha,\ \tau = \alpha t.$$

## Що досліджено

**Аналітично** ([research/analytical_analysis.md](research/analytical_analysis.md)):

- перший інтеграл $H = S + (1 + 1/\rho)I - (1/\rho)\ln I$, траєкторії є його лініями рівня;
- рівноваги заповнюють відрізок $S = 0$; вони негіперболічні, стійкість доведено через $H$: стійкі при $I^* \le 1/(1+\rho)$;
- порогу немає: на відміну від SIR, чутка спалахує при будь-якому $\rho > 0$;
- пік поширювачів $S_{\max} = 1 - \ln(1+\rho)/\rho$ і фінальний розмір $R_\infty = 1 - e^{-(1+\rho)R_\infty}$: при $\rho = 1$ чутку так і не почують 20.3% людей;
- чутливість: похідні і еластичності за $\rho$, індекси Соболя ($\rho$ пояснює 91% розкиду фінального розміру);
- DK і MT мають однакові рівняння з точністю до масштабу часу, але різні випадкові процеси: раннє згасання $1/(2\rho N)$ у DK і порядку $1/N^2$ у MT.

**Розширення:**

- забування $\delta$ дає поріг $\beta > \delta$ і ймовірність раннього згасання $\delta/\beta$;
- prebunking: чутка не розростається, якщо заздалегідь попереджено $p^* = \rho/(1+\rho)$ людей;
- втручання в момент $t_c$: при $\rho = 3$ спростування в $t_c = 2$ дає 73.2% тих, хто почув, проти 98.0% без нього; після піку поширювачів втручання майже нічого не змінює.

**Симуляціями** ([research/computational_experiments.md](research/computational_experiments.md)):

- точна симуляція Gillespie збігається з рівняннями, відхилення спадає як $N^{-1/2}$ (теорема Курца);
- на мережах ER, малого світу і Barabási–Albert чутку чує менше людей, ніж каже mean-field (при $\rho = 1$: 67%, 57% і 49% проти 80%), і з'являється раннє згасання, яке не спадає з $N$;
- на BA чутка оминає людей з малою кількістю зв'язків, особливо тих, чиї сусіди хаби.

Що з цього випливає на практиці, описано в [research/relevance.md](research/relevance.md).

## Запуск

Потрібні Python 3.14 і [uv](https://docs.astral.sh/uv/).

```sh
uv sync                                         # залежності
uv run pytest                                   # тести
uv run rumor-spreading-models                   # усі рисунки в figures/ і числа в results/key_numbers.csv
uv run rumor-spreading-models kurtz prebunk     # лише вибрані експерименти
```

Вебзастосунок локально (Python працює в браузері через Pyodide, потрібен інтернет):

```sh
python3 scripts/build_app.py && python3 -m http.server -d app 8000
```

Потім відкрити <http://localhost:8000>. Деплой на Cloudflare описано в [app/README.md](app/README.md).

## Структура

```
research/                  документи українською
  mathematical_foundation.md   модель, позначення, виведення рівнянь
  analytical_analysis.md       доведення: інтеграл, стійкість, пік, фінальний розмір, розширення
  model_specification.md       контракт для коду: стани, події, параметри, перевірки
  computational_experiments.md експерименти, рисунки, ключові числа
  relevance.md                 мотивація, практичні висновки, обмеження
  literature_review.md         огляд джерел
  references.bib               бібліографія
src/rumor_spreading_models/
  models/                  параметри і праві частини DK та MT
  simulation/              ODE, Gillespie, Monte Carlo, симуляція на мережі
  analysis/                перший інтеграл, рівноваги, стійкість, чутливість, індекси Соболя
  visualization/           рисунки (лише малювання, без обчислень)
  experiments.py           усі експерименти, CLI rumor-spreading-models
  web.py                   точка входу для вебзастосунку
tests/                     pytest
figures/, results/         згенеровані рисунки і дані
app/                       вебзастосунок (HTML, JS, Pyodide)
scripts/build_app.py       копіює пакет у app/py/
```

## Команда

| | Ім'я | GitHub |
|:-:|---|---|
| <img src="https://github.com/mohinska.png?size=80" width="48" alt="mohinska"/> | Марина Огінська | [@mohinska](https://github.com/mohinska) |
| <img src="https://github.com/partum55.png?size=80" width="48" alt="partum55"/> | Назар Михайлищук | [@partum55](https://github.com/partum55) |
| <img src="https://github.com/Ruslan4040.png?size=80" width="48" alt="Ruslan4040"/> | Руслан Довгай | [@Ruslan4040](https://github.com/Ruslan4040) |

## Головні джерела

- Daley, Kendall. [Epidemics and Rumours](https://doi.org/10.1038/2041118a0). Nature, 1964.
- Daley, Kendall. [Stochastic Rumours](https://doi.org/10.1093/imamat/1.1.42). IMA Journal of Applied Mathematics, 1965.
- Maki, Thompson. Mathematical Models and Applications. Prentice-Hall, 1973.
- Kurtz. [Solutions of Ordinary Differential Equations as Limits of Pure Jump Markov Processes](https://doi.org/10.2307/3212147). Journal of Applied Probability, 1970.
- Kurtz. Limit Theorems for Sequences of Jump Markov Processes Approximating Ordinary Differential Processes. Journal of Applied Probability, 1971.
- Sudbury. [The Proportion of the Population Never Hearing a Rumour](https://doi.org/10.2307/3213787). Journal of Applied Probability, 1985.
- Moreno, Nekovee, Pacheco. [Dynamics of Rumor Spreading in Complex Networks](https://doi.org/10.1103/PhysRevE.69.066130). Physical Review E, 2004.
- Nekovee та ін. [Theory of Rumour Spreading in Complex Social Networks](https://doi.org/10.1016/j.physa.2006.07.017). Physica A, 2007.
- Vosoughi, Roy, Aral. [The Spread of True and False News Online](https://doi.org/10.1126/science.aap9559). Science, 2018.

Повний список у [research/references.bib](research/references.bib), огляд у [research/literature_review.md](research/literature_review.md).
