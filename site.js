"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const nav = $("#navigation");
const navToggle = $(".nav-toggle");

function openLinkedHonors() {
  if (window.location.hash === "#honors") $("#honors-more").open = true;
}
openLinkedHonors();
window.addEventListener("hashchange", openLinkedHonors);

function setMenu(open) {
  if (open) nav.setAttribute("data-open", "");
  else nav.removeAttribute("data-open");
  navToggle.setAttribute("aria-expanded", String(open));
  navToggle.setAttribute("aria-label", open ? "收起导航" : "展开导航");
  $("use", navToggle).setAttribute("href", open ? "#i-close" : "#i-menu");
}

navToggle.addEventListener("click", () => setMenu(!nav.hasAttribute("data-open")));
nav.addEventListener("click", () => setMenu(false));
document.addEventListener("click", (event) => {
  if (nav.hasAttribute("data-open") && !event.target.closest(".nav-shell")) setMenu(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && nav.hasAttribute("data-open")) {
    setMenu(false);
    navToggle.focus();
  }
});
$(".nav-contact").addEventListener("click", () => setMenu(false));
const compactLayout = window.matchMedia("(max-width: 780px)");
const resetMenu = () => setMenu(false);
if (compactLayout.addEventListener) compactLayout.addEventListener("change", resetMenu);
else if (compactLayout.addListener) compactLayout.addListener(resetMenu);

const sectionLinks = [...$$("a", nav), $(".nav-contact")];
const sections = sectionLinks.map((link) => $(link.hash));
let scrollQueued = false;
function updateLocation() {
  scrollQueued = false;
  let active = sections[0];
  const landmark = Math.min(window.innerHeight * .25, 185);
  for (const section of sections) {
    if (section.getBoundingClientRect().top <= landmark) active = section;
  }
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 5) {
    active = sections[sections.length - 1];
  }
  for (const link of sectionLinks) {
    if (link.hash === "#" + active.id) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
function scheduleLocationUpdate() {
  if (scrollQueued) return;
  scrollQueued = true;
  window.requestAnimationFrame(updateLocation);
}
window.addEventListener("scroll", scheduleLocationUpdate, {passive: true});
window.addEventListener("resize", scheduleLocationUpdate);
updateLocation();

const filters = $$("[data-filter]");
const projects = $$(".project-card");
function filterProjects(value) {
  for (const button of filters) button.setAttribute("aria-pressed", String(button.dataset.filter === value));
  let count = 0;
  for (const project of projects) {
    project.hidden = value !== "all" && project.dataset.kind !== value;
    if (!project.hidden) count++;
  }
  $("#filter-status").textContent = "已显示 " + count + " 个作品";
  scheduleLocationUpdate();
}
filters.forEach((button) => button.addEventListener("click", () => filterProjects(button.dataset.filter)));
$(".project-float").addEventListener("click", () => {
  if ($("#project-matchrip").hidden) filterProjects("all");
});

const frames = [
  {base: "assets/demo-preferences", label: "填写出行偏好与约束", alt: "Matchrip 的出行偏好采集表单"},
  {base: "assets/demo-route", label: "在地图上查看推荐线路与停靠点", alt: "Matchrip 在线路地图中标记推荐停靠点"},
  {base: "assets/demo-explanation", label: "查看推荐理由和偏好匹配情况", alt: "Matchrip 推荐解释页面中的偏好匹配图"},
];
function setFrame(index) {
  const frame = frames[index];
  const pic = $("#frame-image");
  $("#frame-source").setAttribute("srcset", frame.base + ".webp");
  pic.src = frame.base + ".jpg";
  pic.alt = frame.alt;
  $("#frame-caption").textContent = frame.label;
  $("#frame-counter").textContent = (index + 1) + " / " + frames.length;
  $$("[data-frame]").forEach((button) => button.setAttribute("aria-pressed", String(Number(button.dataset.frame) === index)));
}
$$("[data-frame]").forEach((button) => button.addEventListener("click", () => setFrame(Number(button.dataset.frame))));

const modal = $("#case-modal");
if (typeof modal.showModal === "function") {
  let returnLink;
  let marker;
  let activePanel;

  $$("[data-case-link]").forEach((link) => link.addEventListener("click", (event) => {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || modal.open) return;
    const section = document.getElementById(link.hash.slice(1));
    if (!section) return;
    event.preventDefault();
    if (section.id === "match-dialog") setFrame(0);
    returnLink = link;
    activePanel = section;
    marker = document.createComment("project details");
    section.parentNode.replaceChild(marker, section);
    modal.appendChild(section);
    modal.setAttribute("aria-labelledby", section.getAttribute("aria-labelledby"));
    modal.showModal();
    modal.scrollTop = 0;
    document.body.classList.add("modal-open");
    $("[data-close]", section).focus({preventScroll: true});
  }));

  modal.addEventListener("click", (event) => {
    if (event.target.closest("[data-close]")) {
      event.preventDefault();
      modal.close();
    } else if (event.target === modal) {
      const box = modal.getBoundingClientRect();
      if (event.clientX < box.left || event.clientX > box.right ||
          event.clientY < box.top || event.clientY > box.bottom) modal.close();
    }
  });

  modal.addEventListener("close", () => {
    document.body.classList.remove("modal-open");
    if (marker && marker.parentNode) marker.parentNode.replaceChild(activePanel, marker);
    if (returnLink) returnLink.focus({preventScroll: true});
    activePanel = marker = returnLink = null;
  });
}

const cards = [
  {kind:"skill", icon:"code", name:"AI Agent 开发", text:"我用 Claude Code、Codex 和 Python 搭建工作流，让游客的自然语言需求进入推荐流程。"},
  {kind:"skill", icon:"data", name:"Python 与 SQL", text:"在旅行社实习时，我用 SQL 查询与汇总业务数据。在研究中，我用 Python 把游记整理成可分析的城际联系。"},
  {kind:"skill", icon:"scope", name:"模型评估与解释", text:"我比较模型在同一任务上的表现，用 SHAP 分析关键变量，并用 A/B 实验与因果推断的思路设计评估。"},
  {kind:"skill", icon:"plan", name:"产品与项目推进", text:"作为国家级大创第一负责人，我把旅行推荐拆成数据、模型、交互和部署任务，与团队一起推进到可演示的产品。"},
  {kind:"life", icon:"fitness", name:"健体与健身模特", text:"训练之外，我也上过健体和健身模特的比赛舞台。制定计划、记录状态、逐周调整，是我喜欢的备赛节奏。"},
  {kind:"life", icon:"game", name:"王者荣耀", text:"我喜欢团队竞技，也会复盘游戏里的配合与决策。拿过三个省标，巅峰赛达到 1900 分，排位达到荣耀 60 星。"}
];
let deckKind = "all";
let current = 0;
let visited = new Set([0]);
const deckArt = $(".deck-visual");
deckArt.addEventListener("animationend", () => deckArt.classList.remove("drawing"));

function availableCards() {
  return cards.map((card, index) => ({kind: card.kind, index: index})).filter((card) => deckKind === "all" || card.kind === deckKind);
}
function showCard(cardIndex, animate) {
  current = cardIndex;
  visited.add(cardIndex);
  const card = cards[cardIndex];
  $("#skill-icon").setAttribute("href", "#i-" + card.icon);
  $("#skill-type").textContent = card.kind === "skill" ? "技能卡" : "兴趣卡";
  $("#skill-name").textContent = card.name;
  $("#skill-desc").textContent = card.text;
  $("#deck-counter").textContent = visited.size + " / " + availableCards().length;
  if (animate && !reducedMotion.matches) {
    deckArt.classList.remove("drawing");
    void deckArt.offsetWidth;
    deckArt.classList.add("drawing");
  }
}
function drawCard() {
  const available = availableCards();
  let pool = available.filter((card) => !visited.has(card.index));
  if (!pool.length) {
    visited.clear();
    pool = available.filter((card) => card.index !== current);
  }
  const choice = pool[Math.floor(Math.random() * pool.length)] || available[0];
  showCard(choice.index, true);
}
$("#draw-card").addEventListener("click", drawCard);
$$("[data-deck]").forEach((button) => button.addEventListener("click", () => {
  if (button.dataset.deck === deckKind) return;
  deckKind = button.dataset.deck;
  $$("[data-deck]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
  visited = new Set();
  const available = availableCards();
  showCard((available.find((card) => card.index === current) || available[0]).index, true);
}));

const emailLink = $(".contact-address");
$("#copy-email").addEventListener("click", async () => {
  const email = emailLink.textContent.trim();
  const feedback = $("#copy-status");
  try {
    if (!navigator.clipboard || !navigator.clipboard.writeText) throw new Error("Clipboard unavailable");
    await navigator.clipboard.writeText(email);
    feedback.textContent = "已复制邮箱";
  } catch (error) {
    const range = document.createRange();
    range.selectNodeContents(emailLink);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    let copied = false;
    try { copied = document.execCommand("copy"); } catch (error) { /* The selection remains available for manual copy. */ }
    feedback.textContent = copied ? "已复制邮箱" : "邮箱已选中，可手动复制";
    if (copied) selection.removeAllRanges();
  }
});

document.documentElement.classList.add("interactive");
