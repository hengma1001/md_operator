FROM python:3.12

RUN python -m pip install --upgrade pip \
    && python -m pip install 'flit>=3.8.0'

ENV FLIT_ROOT_INSTALL=1

COPY pyproject.toml .
RUN touch README.md \
    && mkdir -p src/md_operator \
    && python -m flit install --only-deps --deps develop \
    && rm -r pyproject.toml README.md src
