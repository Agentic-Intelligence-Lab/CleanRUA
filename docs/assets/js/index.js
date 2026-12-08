// Copy BibTeX to clipboard
function copyBibTeX() {
  const bibtexElement = document.getElementById('bibtex-code');
  const button = document.querySelector('.copy-bibtex-btn');
  const copyText = button ? button.querySelector('.copy-text') : null;

  if (!bibtexElement || !button || !copyText) return;

  const markCopied = function () {
    button.classList.add('copied');
    copyText.textContent = 'Cop';
    setTimeout(function () {
      button.classList.remove('copied');
      copyText.textContent = 'Copy';
    }, 1800);
  };

  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(bibtexElement.textContent).then(markCopied).catch(function () {
      fallbackCopy(bibtexElement.textContent, markCopied);
    });
  } else {
    fallbackCopy(bibtexElement.textContent, markCopied);
  }
}

function fallbackCopy(text, onDone) {
  const textArea = document.createElement('textarea');
  textArea.value = text;
  document.body.appendChild(textArea);
  textArea.select();
  document.execCommand('copy');
  document.body.removeChild(textArea);
  onDone();
}

// Scroll to top functionality
function scrollToTop() {
  window.scrollTo({
    top: 0,
    behavior: 'smooth'
  });
}

window.addEventListener('scroll', function () {
  const scrollButton = document.querySelector('.scroll-to-top');
  if (!scrollButton) return;
  if (window.pageYOffset > 300) {
    scrollButton.classList.add('visible');
  } else {
    scrollButton.classList.remove('visible');
  }
});

// Side navigation: highlight the section being read
function updateActiveNav() {
  const links = Array.from(document.querySelectorAll('.side-nav li a[href^="#"]'));
  if (!links.length) return;
  const marker = window.innerHeight * 0.3;
  let active = links[0];
  links.forEach(function (link) {
    const section = document.querySelector(link.getAttribute('href'));
    if (section && section.getBoundingClientRect().top <= marker) active = link;
  });
  if (window.innerHeight + window.pageYOffset >= document.body.scrollHeight - 2) active = links[links.length - 1];
  links.forEach(function (link) {
    link.classList.toggle('is-active', link === active);
  });
}

window.addEventListener('scroll', updateActiveNav, { passive: true });
window.addEventListener('resize', updateActiveNav);
document.addEventListener('DOMContentLoaded', updateActiveNav);
