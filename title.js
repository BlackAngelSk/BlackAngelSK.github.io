/* Typewriter effect for the browser tab title.
 * Re-reads the title whenever the i18n engine switches language. */
(function () {
    'use strict';

    var title = document.title || 'BlackAngelSK.github.io';
    var i = 1;
    var direction = 1;

    function tick() {
        if (i > title.length) i = title.length - 1;
        if (i < 1) i = 1;
        document.title = title.substring(0, i);
        if (i === title.length) direction = -1;
        else if (i === 1) direction = 1;
        i += direction;
    }

    window.addEventListener('i18n:change', function () {
        title = document.title || title;
        i = 1;
        direction = 1;
        tick();
    });

    setInterval(tick, 400);
})();
