const dishGrid = document.getElementById("dishGrid");
const messageBar = document.getElementById("globalMessage");

function setMessage(text, type = "") {
  messageBar.textContent = text || "";
  messageBar.classList.toggle("warn", type === "warn");
}

function ingredientCards(items) {
  return items
    .map((item) => {
      const name = item?.name || "";
      const image = item?.image || "";
      return `
        <div class="ingredient-item">
          <div class="ingredient-image-shell">
            <img class="ingredient-image" src="${image}" alt="${name} 图片" loading="lazy" />
          </div>
          <span class="ingredient-name">${name}</span>
        </div>
      `;
    })
    .join("");
}

function createDishCard(dish) {
  const card = document.createElement("button");
  card.type = "button";
  card.className = "dish-card";
  card.dataset.id = dish.id;

  card.innerHTML = `
    <div class="dish-main">
      <div class="dish-copy">
        <h2 class="dish-name">${dish.name}</h2>
        <p class="dish-subtitle">${dish.subtitle}</p>
        <p class="dish-desc">${dish.description}</p>
      </div>
      <div class="dish-thumb-shell">
        <img class="dish-thumb" src="${dish.thumbnail}" alt="${dish.name} 缩略图" loading="lazy" />
      </div>
    </div>
    <div class="dish-detail-panels">
      <div class="ingredient-panel">
        <p class="ingredient-title">需要原材料（悬浮查看食材图）</p>
        <div class="ingredient-list">${ingredientCards(dish.ingredients)}</div>
      </div>
    </div>
    <p class="card-tip">悬停可查看原材料，点击开始演示</p>
  `;

  card.addEventListener("mouseenter", () => card.classList.add("hovering"));
  card.addEventListener("mouseleave", () => card.classList.remove("hovering"));
  card.addEventListener("focus", () => card.classList.add("hovering"));
  card.addEventListener("blur", () => card.classList.remove("hovering"));
  card.addEventListener("click", () => onDishSelected(dish.id, dish.name));
  return card;
}

async function loadDishes() {
  setMessage("正在加载菜品...");
  try {
    const resp = await fetch("/api/dishes");
    const payload = await resp.json();

    if (!resp.ok) {
      throw new Error(payload.message || "加载菜品失败");
    }

    const dishes = payload.dishes || [];
    dishGrid.innerHTML = "";
    dishes.forEach((dish) => dishGrid.appendChild(createDishCard(dish)));

    setMessage("请选择一道菜品开始演示。");
  } catch (err) {
    setMessage(`加载失败: ${err.message}`, "warn");
  }
}

async function onDishSelected(dishId, dishName) {
  setMessage(`已选择 ${dishName}，正在进入机器人画面...`);

  const allCards = Array.from(document.querySelectorAll(".dish-card"));
  allCards.forEach((card) => {
    card.disabled = true;
    card.style.opacity = "0.7";
  });

  try {
    const resp = await fetch("/api/select-dish", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dishId }),
    });

    const payload = await resp.json();
    if (!resp.ok) {
      throw new Error(payload.message || "进入相机页面失败");
    }

    setMessage(payload.message || "已进入相机演示模式，正在跳转...");
    window.location.href = payload.redirect || "/camera";
  } catch (err) {
    setMessage(`进入失败: ${err.message}`, "warn");
    allCards.forEach((card) => {
      card.disabled = false;
      card.style.opacity = "1";
    });
  }
}

loadDishes();
