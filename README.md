# tinynn

Учебная библиотека на Python для построения и обучения многослойных
перцептронов (MLP). Цель проекта — разобраться, как сеть вычисляет
предсказание и как градиент ошибки проходит от выхода к каждому слою.
Все вычисления, включая производные, реализуем вручную на NumPy.

Практическая задача — предсказать медианную стоимость жилья в районах
Калифорнии и сравнить четыре конфигурации сети на данных California Housing.

## Установка для разработки

Понадобится Python 3.11 или новее. Из корня репозитория выполните:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Флаг `-e` позволяет редактировать исходный код и сразу использовать изменения
при следующем запуске Python. Вариант установки `dev` добавляет pytest.

Проверка установки:

```bash
python -I -c "import tinynn; print(tinynn.__file__)"
```

Команда выведет путь к `tinynn/__init__.py` в этом репозитории.

## Как работает Linear

Пусть у нас один объект с двумя признаками `[1, 2]`. Зададим веса `[3, 4]`
и смещение `1`. Слой предскажет `1 · 3 + 2 · 4 + 1 = 12`. Если правильный
ответ — `11`, то квадрат ошибки равен `(12 − 11)² = 1`, а его производная
по предсказанию — `2 · (12 − 11) = 2`.

```python
import numpy as np
from tinynn import nn

layer = nn.Linear(2, 1)
layer.weight.data[:] = [[3, 4]]
layer.bias.data[:] = [1]

x = np.array([[1.0, 2.0]])
y = layer.forward(x)
dy = 2 * (y - 11)
dx = layer.backward(dy)

print(dx)                 # [[6. 8.]]
print(layer.weight.grad)  # [[2. 4.]]
print(layer.bias.grad)    # [2.]
```

Каждая строка `X` описывает один объект, каждая строка `W` — веса одного
выходного нейрона. Прямой проход вычисляет `Y = X @ W.T + b`.
Для градиента ошибки по выходу `dY` правило цепочки даёт:

| Градиент | Формула | Почему |
|---|---|---|
| По входу | `dX = dY @ W` | Каждый вход влияет на выходы через соответствующие веса. |
| По весам | `dW = dY.T @ X` | Вклад объекта в градиент веса пропорционален значению признака. |
| По смещению | `db = dY.sum(axis=0)` | Все объекты используют одно смещение на выходной нейрон. |

`forward` сохраняет последний вход для `backward`. Обратный проход возвращает
`dX` предыдущему слою и перезаписывает градиенты параметров. Метод
`parameters()` возвращает сами параметры `weight` и `bias`.

## Среднеквадратичная ошибка (MSELoss)

Возьмём тот же слой и добавим второй объект. Предсказания равны `12` и `5`,
правильные ответы — `11` и `8`. Ошибки составят `1` и `−3`, а среднее
их квадратов — `(1² + (−3)²) / 2 = 5`.

```python
from tinynn.losses import MSELoss

criterion = MSELoss()
x = np.array([[1.0, 2.0], [0.0, 1.0]])
target = np.array([[11.0], [8.0]])

prediction = layer.forward(x)
loss = criterion.forward(prediction, target)
dy = criterion.backward()
dx = layer.backward(dy)

print(loss)               # 5.0
print(dy.ravel())         # [ 1. -3.]
print(layer.weight.grad)  # [[ 1. -1.]]
```

Для каждого предсказания $\hat y_i$ обозначим ошибку через
$e_i = \hat y_i - y_i$. Производная квадрата ошибки равна $2e_i$,
а усреднение добавляет множитель $1/N$:

$$
L = \frac{1}{N}\sum_{i=1}^{N}e_i^2, \qquad
\frac{\partial L}{\partial \hat y_i} = \frac{2e_i}{N}.
$$

`prediction` и `target` должны иметь одинаковую форму `(batch, outputs)`.
Здесь `N` — число всех элементов: для трёх объектов с двумя выходами `N = 6`.
`MSELoss.backward()` уже учитывает деление на `N`, поэтому `Linear.backward()`
просто суммирует вклады объектов в градиенты параметров.

## Активации Sigmoid и Tanh

Между двумя линейными слоями ставят нелинейную функцию активации.
Она применяется к каждому элементу отдельно. Обе активации сохраняют
выход `y` и используют его для вычисления градиента по входу `dx`.

| Слой | Прямой проход | Обратный проход |
|---|---|---|
| `nn.Sigmoid()` | $y = 1 / (1 + e^{-x})$ | `dx = dy * y * (1 - y)` |
| `nn.Tanh()` | $y = \tanh(x)$ | `dx = dy * (1 - y**2)` |

Например, при `x = 0` производная сигмоиды равна `0.25`, а производная
гиперболического тангенса — `1`. Посмотрим, как каждая из них передаст
градиент `2` предыдущему слою:

```python
import numpy as np
from tinynn import nn

x = np.array([[0.0]])
dy = np.array([[2.0]])
for layer in (nn.Sigmoid(), nn.Tanh()):
    y = layer.forward(x)
    dx = layer.backward(dy)
    print(y.item(), dx.item())
# Sigmoid: 0.5 0.5
# Tanh:    0.0 2.0
```

Для устойчивости вычислений `Sigmoid` использует `z = exp(-abs(x))`.
При отрицательном `x` получаем `z / (1 + z)`, при остальных значениях —
`1 / (1 + z)`. В обоих случаях `z` лежит в пределах от `0` до `1`.

## Обучение прямой с SGD

Пусть сеть получает три пары чисел: `(-1, -1)`, `(0, 1)` и `(1, 3)`.
Нужно подобрать коэффициенты прямой `y = wx + b`. Начнём с нулевых
коэффициентов и на каждом шаге будем вычитать из параметра его градиент,
умноженный на скорость обучения `lr`.

```python
import numpy as np
from tinynn import nn, optim
from tinynn.losses import MSELoss

x = np.array([[-1.0], [0.0], [1.0]])
target = np.array([[-1.0], [1.0], [3.0]])
model = nn.Linear(1, 1)
model.weight.data.fill(0)
model.bias.data.fill(0)
criterion = MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(100):
    prediction = model.forward(x)
    loss = criterion.forward(prediction, target)
    model.backward(criterion.backward())
    optimizer.step()

print(model.weight.data.item(), model.bias.data.item())  # ≈ 2 и 1
```

На первом шаге `dw = -8/3`, `db = -2`. После `step()` получаем `w ≈ 0.267`,
`b = 0.2`. Каждый следующий `backward()` записывает градиенты заново.
Здесь один шаг использует все три объекта. Если брать случайные мини-батчи,
то же правило обновления даёт стохастический градиентный спуск (SGD).

## Сеть из нескольких слоёв

`Sequential` передаёт выход каждого слоя следующему. Например, первый
`Linear` превращает два признака в три числа, `ReLU` заменяет отрицательные
числа нулями, а последний `Linear` даёт одно предсказание на объект.

```python
import numpy as np
from tinynn import nn
from tinynn.losses import MSELoss

rng = np.random.default_rng(42)
model = nn.Sequential(
    nn.Linear(2, 3, rng=rng),
    nn.ReLU(),
    nn.Linear(3, 1, rng=rng),
)
x = np.array([[1.0, -2.0], [-1.0, 1.0]])
target = np.array([[2.0], [-0.5]])
criterion = MSELoss()
prediction = model.forward(x)
loss = criterion.forward(prediction, target)
d_prediction = criterion.backward()
dx = model.backward(d_prediction)

print(prediction.shape, dx.shape)  # (2, 1) (2, 2)
print(len(model.parameters()))     # 4: веса и смещения двух слоёв
```

При обратном проходе градиент идёт от последнего `Linear` к первому.
`ReLU` пропускает его там, где выход положителен: `dx = dy * (y > 0)`.
В точке излома `x = 0` выбираем производную `0`. Для каждой позиции
создаём отдельный экземпляр слоя: он хранит данные своего прямого прохода.

## Как Adam выбирает размер шага

Для каждого веса и смещения Adam хранит два скользящих средних: `m` для
градиента `g` и `v` для его квадрата. Оба начинаются с нуля, поэтому
на шаге `t` их нужно скорректировать:

```text
m = beta1 * m + (1 - beta1) * g
v = beta2 * v + (1 - beta2) * g²
m_hat = m / (1 - beta1ᵗ)
v_hat = v / (1 - beta2ᵗ)
parameter -= lr * m_hat / (sqrt(v_hat) + eps)
```

Числитель задаёт направление с учётом прошлых градиентов, знаменатель
учитывает их величину. `eps` защищает от деления на ноль. Счётчик `t`
увеличивается один раз за вызов `step()` для всей сети.

```python
import numpy as np
from tinynn import nn, optim

weight = nn.Parameter(np.array([1.0]))
optimizer = optim.Adam([weight], lr=0.1, beta1=0.5, beta2=0.5)
for gradient in (1, -1):
    weight.grad[:] = gradient
    optimizer.step()
    print(round(weight.data.item(), 4))  # 0.9, затем 0.9333
```

На втором шаге `m = −0.25`, `v = 0.75`, а после коррекции `m_hat = −1/3`
и `v_hat = 1`. Градиент сменил знак, и вес вырос примерно на `0.0333`.
Для обучения сети достаточно создать `optim.Adam(model.parameters())`
один раз перед циклом, чтобы сохранить историю градиентов между шагами.

## Обучение на мини-батчах

В эксперименте минимизируем `J = 0.5 * MSE`. Множитель `0.5` сокращает
двойку в производной квадрата. Для одного выхода и батча из `B` объектов
получаем `d_prediction = (prediction - target) / B`. Например, при `x = 2`,
`w = 1`, `b = 1` и цели `1` предсказание равно `3`. Тогда `J = 2`,
`dw = 2 · 2 = 4`, `db = 2`.

Запустите пример из корня репозитория:

```python
import numpy as np
from experiments.regression import fit
from tinynn import nn, optim

rng = np.random.RandomState(42)
x = np.arange(-2.0, 3.0)[:, None]
target = 2 * x + 1
model = nn.Linear(1, 1, rng=rng)
optimizer = optim.SGD(model.parameters(), lr=0.1)
history = fit(model, optimizer, x, target, epochs=20, batch_size=2, rng=rng)
print(history[0], history[-1])
```

В начале каждой эпохи `fit` перемешивает индексы объектов. Из пяти пар
получаются батчи размером `2`, `2` и `1`. На каждом батче считаем потери
до обновления параметров и делаем один шаг. В историю записываем
`(2 · J₁ + 2 · J₂ + J₃) / 5`, чтобы каждый объект имел одинаковый вес.

## Тесты

Запустить тесты, включая проверку градиентов методом конечных разностей:
`python -m pytest -q`.
