{{- define "aegis-rca.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "aegis-rca.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "aegis-rca.labels" -}}
app.kubernetes.io/name: {{ include "aegis-rca.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/part-of: aegis-rca
{{- end -}}

{{- define "aegis-rca.postgresHost" -}}
{{- if .Values.postgres.external.enabled -}}
{{- .Values.postgres.external.host -}}
{{- else -}}
{{ include "aegis-rca.fullname" . }}-postgres
{{- end -}}
{{- end -}}
