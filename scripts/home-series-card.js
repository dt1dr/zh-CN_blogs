'use strict';

// On the homepage the aside "最新文章" card repeats the first posts of the main
// list. Replace it there with a card listing every series (post count and last
// update), linked to the category page of the series. Other pages keep the
// recent-posts card.

const { escapeHTML } = require('hexo-util');

const RECENT_CARD_OPEN = '<div class="card-widget card-recent-post">';

// Index of the end of the <div> element that starts at `start`.
function findDivEnd(html, start) {
  const tag = /<\/?div\b[^>]*>/g;
  tag.lastIndex = start;
  let depth = 0;
  let m;
  while ((m = tag.exec(html))) {
    depth += m[0][1] === '/' ? -1 : 1;
    if (depth === 0) return tag.lastIndex;
  }
  return -1;
}

// The innermost category of a post, e.g. 数值计算 for [数学, 数值计算].
function deepestCategory(post) {
  const cats = post.categories.toArray();
  const parents = new Set(cats.map((c) => c.parent).filter(Boolean));
  return cats.find((c) => !parents.has(c._id)) || cats[0];
}

function collectSeries(hexo) {
  const groups = new Map();
  hexo.locals
    .get('posts')
    .sort('date')
    .each((post) => {
      if (!post.series) return;
      const name = String(post.series);
      const group = groups.get(name) || { name, posts: [] };
      group.posts.push(post);
      groups.set(name, group);
    });

  const urlFor = hexo.extend.helper.get('url_for').bind(hexo);
  return [...groups.values()]
    .map(({ name, posts }) => {
      const first = posts[0];
      const last = posts[posts.length - 1];
      const category = deepestCategory(first);
      return {
        name,
        count: posts.length,
        updated: last.date.format('YYYY-MM-DD'),
        updatedAt: last.date.valueOf(),
        url: urlFor(category ? category.path : first.path),
      };
    })
    .sort((a, b) => b.updatedAt - a.updatedAt);
}

function renderCard(series) {
  const items = series
    .map(
      (s) =>
        `<li><a class="series-nav-link" href="${s.url}" title="${escapeHTML(s.name)}">` +
        `<span class="series-nav-name">${escapeHTML(s.name)}</span>` +
        `<span class="series-nav-meta">${s.count} 篇 · ${s.updated}</span></a></li>`,
    )
    .join('');
  return (
    '<div class="card-widget card-series-nav">' +
    '<div class="item-headline"><span>文章系列</span></div>' +
    `<ul class="series-nav-list">${items}</ul></div>`
  );
}

let cache = null;
hexo.on('generateBefore', () => {
  cache = null;
});

hexo.extend.filter.register('after_render:html', function (html, data) {
  // Only whole homepage documents; partials go through this filter too.
  if (!data || !data.page || !data.page.__index) return html;
  if (!html.includes('</html>')) return html;

  const archives = this.extend.helper.get('url_for').call(this, this.config.archive_dir + '/');
  const heading = data.page.current > 1 ? '往期文章' : '最新文章';
  const feed = '<div class="recent-post-items">';
  html = html.replace(feed,
    '<div class="feed-heading">' +
    `<h2>${heading}</h2><a href="${archives}">全部 ${this.locals.get('posts').length} 篇</a></div>` + feed,
  );

  const start = html.indexOf(RECENT_CARD_OPEN);
  if (start === -1) return html;
  const end = findDivEnd(html, start);
  if (end === -1) return html;

  if (!cache) cache = renderCard(collectSeries(this));
  return html.slice(0, start) + cache + html.slice(end);
});
