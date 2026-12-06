/* 公网 /beta/ 默认进入 Beta 示例；离线 app.html 仍默认标准版。 */
(function () {
  var params = new URLSearchParams(window.location.search);
  var publicBeta = window.location.pathname.indexOf('/beta/') !== -1;
  var beta = params.get('mode') === 'beta' || (publicBeta && params.get('mode') !== 'standard');
  var sample = params.get('sample') === '1' || (publicBeta && beta && params.get('sample') !== '0');
  if (sample && window.RFMAP_SAMPLE && window.RFMapStudio) {
    window.RFMapStudio.applyProject(JSON.parse(JSON.stringify(window.RFMAP_SAMPLE)));
  }
  if (window.RFMapStudio) window.RFMapStudio.setMode(beta ? 'beta' : 'standard');
})();
