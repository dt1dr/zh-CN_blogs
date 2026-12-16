'use strict';

// Load source/css/custom.css after the theme stylesheet, respecting `root`.
const href = hexo.extend.helper.get('url_for').call(hexo, '/css/custom.css');
hexo.extend.injector.register('head_end', `<link rel="stylesheet" href="${href}">`);
