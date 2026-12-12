# Existing locally inspected official Alpine image. Test use only, not a release.
FROM alpine@sha256:f59abe656b692d901e184be3445e084786602108599d2a51d229c0f5a48c71bf
LABEL org.opencontainers.image.source="https://github.com/minio/minio"
LABEL org.opencontainers.image.revision="9e49d5e7a648f00e26f2246f4dc28e6b07f8c84a"
LABEL dsnnml.purpose="isolated-synthetic-minio-acceptance-not-production"
RUN mkdir /data /certs && chown 65532:65532 /data /certs
COPY --chmod=0555 minio /usr/local/bin/minio
COPY LICENSE /usr/share/licenses/minio/LICENSE
USER 65532:65532
WORKDIR /data
EXPOSE 9000
ENTRYPOINT ["/usr/local/bin/minio"]
CMD ["server", "/data", "--address", ":9000", "--console-address", ":9001", "--certs-dir", "/certs"]
