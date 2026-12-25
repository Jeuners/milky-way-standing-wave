// Prints ../preprint.html and ../preprint_de.html to PDF (needs: npm install playwright)
const { chromium } = require('playwright'), path = require('path');
(async () => {
  const b = await chromium.launch();
  for (const n of ['preprint', 'preprint_de']) {
    const p = await b.newPage();
    await p.goto('file://' + path.resolve(__dirname, `../${n}.html`));
    await p.pdf({ path: path.resolve(__dirname, `../${n}.pdf`), preferCSSPageSize: true, displayHeaderFooter: true, headerTemplate: '<i></i>',
      footerTemplate: '<div style="font-size:8px;width:100%;text-align:center;color:#666"><span class="pageNumber"></span></div>' });
  }
  await b.close();
})();
