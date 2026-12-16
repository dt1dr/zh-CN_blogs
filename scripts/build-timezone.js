'use strict';

// Hexo's permalink generator uses the process timezone for post dates.
if (hexo.config.timezone) {
  process.env.TZ = hexo.config.timezone;
}
