# Code signing policy / Política de firma de código

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

## English

### What is signed

Only the Windows executable of Target Trial Facilitator (`TTF-<version>-windows-x64.exe`) published in the
[Releases](https://github.com/cgt1989/TTF/releases) of this repository is signed. It is built from the tagged source code of this
repository by the GitHub Actions workflow [`.github/workflows/build.yml`](../.github/workflows/build.yml) on GitHub-hosted runners,
tested (test suite, self-test of the executable and start of the interface) and only then submitted to SignPath for signing. No
binary built outside this workflow is signed, and the project does not sign software developed by third parties. The SHA-256
checksum of every published executable is attached to its release.

TTF is released under the [MIT License](../LICENSE). The executable bundles Python and open source libraries (Streamlit, NumPy,
pandas, SciPy, statsmodels, matplotlib, Jinja2 and their dependencies) under their own open source licenses.

### Team roles

| Role | Members |
|---|---|
| Committers and reviewers | [Carlos González-Torres](https://github.com/cgt1989) |
| Approvers | [Carlos González-Torres](https://github.com/cgt1989) |

Committers may modify the source code. Every change is merged into the `main` branch through a pull request that runs the test
suite and the build of the executable. Each signing request must be approved manually in SignPath by an approver, only for tagged
releases whose version matches the version declared in the source code. Team members use multi-factor authentication for GitHub
and SignPath.

### Privacy policy

This program will not transfer any information to other networked systems unless specifically requested by the user or the
person installing or operating it. TTF runs a local server that is only reachable from the same computer (`127.0.0.1`); the data
sets, configurations and reports never leave the computer, and usage statistics of the underlying Streamlit framework are
disabled. User preferences (language and the welcome window) are stored in a local file of the user profile.

## Español

### Qué se firma

Solo se firma el ejecutable para Windows de Target Trial Facilitator (`TTF-<versión>-windows-x64.exe`) publicado en las
[Releases](https://github.com/cgt1989/TTF/releases) de este repositorio. Se compila a partir del código fuente etiquetado de este
repositorio mediante el flujo de GitHub Actions [`.github/workflows/build.yml`](../.github/workflows/build.yml), en ejecutores
alojados por GitHub; se prueba (batería de pruebas, autotest del ejecutable e inicio de la interfaz) y solo entonces se envía a
SignPath para su firma. No se firma ningún binario compilado fuera de ese flujo ni software desarrollado por terceros. Cada release
incluye la suma de verificación SHA-256 del ejecutable publicado.

TTF se distribuye bajo la [licencia MIT](../LICENSE). El ejecutable incluye Python y bibliotecas de código abierto (Streamlit, NumPy,
pandas, SciPy, statsmodels, matplotlib, Jinja2 y sus dependencias), cada una bajo su propia licencia de código abierto.

### Roles del equipo

| Rol | Integrantes |
|---|---|
| Autores de cambios y revisores | [Carlos González-Torres](https://github.com/cgt1989) |
| Aprobadores | [Carlos González-Torres](https://github.com/cgt1989) |

Los cambios se incorporan a la rama `main` mediante pull requests que ejecutan la batería de pruebas y la compilación del
ejecutable. Cada solicitud de firma debe ser aprobada manualmente en SignPath por un aprobador, solo para releases etiquetadas cuya
versión coincida con la declarada en el código fuente. Los integrantes del equipo usan autenticación multifactor en GitHub y SignPath.

### Política de privacidad

Este programa no transfiere información a otros sistemas en red, salvo que lo solicite expresamente el usuario o la persona que lo
instala u opera. TTF ejecuta un servidor local accesible solo desde el mismo equipo (`127.0.0.1`); las bases de datos,
configuraciones e informes nunca salen del equipo y las estadísticas de uso del marco Streamlit están desactivadas. Las preferencias
del usuario (idioma y ventana de bienvenida) se guardan en un archivo local del perfil del usuario.
