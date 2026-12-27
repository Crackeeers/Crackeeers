'use strict'

const $ = selector => document.querySelector(selector)
const all = selector => [...document.querySelectorAll(selector)]
const localeButton = $('#language')
const query = new URL(location.href).searchParams.get('lang')
const initialTitle = document.title
let isEnglish = false

// Store the Chinese strings in memory, so the same HTML remains readable without JS.
const translations = []
for (const [attribute, property] of [['en', 'textContent'], ['alt', 'alt'], ['label', 'ariaLabel']]) {
  for (const node of all('[data-' + attribute + ']')) {
    const zh = property === 'ariaLabel' ? node.getAttribute('aria-label') : node[property]
    translations.push(en => {
      const text = en ? node.dataset[attribute] : zh
      if (property === 'ariaLabel') node.setAttribute('aria-label', text)
      else node[property] = text
    })
  }
}

const preview = $('#slide-img')
const slideButtons = all('[data-slide]')
function showSlide(button) {
  for (const item of slideButtons) item.setAttribute('aria-pressed', String(item === button))
  preview.src = 'assets/demo-' + button.dataset.slide + '.jpg'
  preview.alt = 'Matchrip · ' + button.textContent.trim()
  $('#slide-link').href = 'matchrip-demo.html' + (isEnglish ? '?lang=en' : '') + '#' + button.dataset.slide
}

function setLanguage(en) {
  isEnglish = en
  document.documentElement.lang = en ? 'en' : 'zh-CN'
  document.title = en ? (preview ? 'Bingran Wang · Information Management and Information Systems' : 'Matchrip · Bingran Wang') : initialTitle
  translations.forEach(update => update(en))
  localeButton.textContent = en ? '中文' : 'EN'
  localeButton.setAttribute('aria-label', en ? '切换到中文' : 'Switch to English')
  for (const link of all('a[href^="matchrip-demo.html"],a[href^="index.html"]')) {
    const url = new URL(link.href)
    if (en) url.searchParams.set('lang', 'en')
    else url.searchParams.delete('lang')
    link.setAttribute('href', url.pathname.split('/').pop() + url.search + url.hash)
  }
  if (preview) showSlide($('[data-slide][aria-pressed="true"]'))
  if ($('#copy-status')) $('#copy-status').textContent = ''
}

let preferred = 'zh'
try { preferred = localStorage.getItem('bw-language') || 'zh' } catch {}
setLanguage((query || preferred) === 'en')
localeButton.hidden = false
localeButton.addEventListener('click', () => {
  setLanguage(!isEnglish)
  try {
    const url = new URL(location.href)
    const value = isEnglish ? 'en' : 'zh'
    url.searchParams.set('lang', value)
    history.replaceState(null, '', url.href)
    localStorage.setItem('bw-language', value)
  } catch {}
})

if (preview) {
  $('.slides').hidden = false
  for (const button of slideButtons) button.addEventListener('click', () => showSlide(button))
  const copy = $('#copy-email')
  const status = $('#copy-status')
  copy.hidden = false
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('#email').textContent.trim())
      status.textContent = isEnglish ? 'Email address copied.' : '邮箱已复制。'
    } catch {
      const range = document.createRange()
      range.selectNodeContents($('#email'))
      const selection = window.getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
      status.textContent = isEnglish ? 'Address selected. Use your device’s copy command.' : '已选中邮箱，请使用系统复制功能。'
    }
  })
  function revealHash() {
    const target = document.getElementById(location.hash.slice(1))
    if (!target) return
    const details = target.closest('details')
    if (details) {
      details.open = true
      const article = target.closest('article')
      requestAnimationFrame(() => (article || target).scrollIntoView())
    }
  }
  revealHash()
  window.addEventListener('hashchange', revealHash)
  for (const link of all('#navigation a')) {
    link.addEventListener('click', () => {
      const anchor = $(link.hash)
      if (anchor) {
        anchor.tabIndex = -1
        anchor.focus({ preventScroll: true })
      }
    })
  }
}
